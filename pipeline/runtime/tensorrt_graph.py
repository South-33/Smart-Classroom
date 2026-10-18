"""Bounded CUDA graphs for the fixed camera geometry of Jetson YOLO models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from pipeline.runtime.jetson_performance import is_jetson
from pipeline.runtime.config import DEFAULT_TOPDOWN_POSE_INPUT
from pipeline.runtime.timing_trace import stage_marker


def copy_to_reusable_cpu(
    tensor: torch.Tensor,
    buffer: torch.Tensor | None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Copy a small TensorRT output into reusable CPU storage."""
    if (
        buffer is None
        or tuple(buffer.shape) != tuple(tensor.shape)
        or buffer.dtype != tensor.dtype
    ):
        buffer = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="cpu")
    buffer.copy_(tensor, non_blocking=False)
    return buffer, buffer.numpy()


def _camera_shapes(engine: Any, max_batch_size: int = 2) -> tuple[tuple[int, ...], ...]:
    declared = tuple(engine.get_tensor_shape("images"))
    minimum, optimum, maximum = (
        engine.get_tensor_profile_shape("images", 0)
        if -1 in declared else (declared, declared, declared)
    )
    width, height = DEFAULT_TOPDOWN_POSE_INPUT
    spatial = (3, height, width)
    if len(optimum) != 4 or any(
        not low <= size <= high
        for low, size, high in zip(minimum[1:], spatial, maximum[1:], strict=True)
    ):
        return ()
    return tuple((batch, *spatial) for batch in range(1, max_batch_size + 1) if minimum[0] <= batch <= maximum[0])


@dataclass
class _CapturedBatch:
    context: Any
    graph: Any
    model_input: torch.Tensor
    outputs: list[torch.Tensor]
    bgr_input: torch.Tensor | None = None
    conversion_buffers: tuple[torch.Tensor, ...] = ()


@dataclass
class _PendingForward:
    outputs: list[torch.Tensor]
    wait_started: Any | None
    wait_ended: Any | None
    started: Any | None
    ended: Any | None
    measure: bool


class YoloCudaGraphs:
    """One owner, one stream, bounded batches; each graph has its own context.

    Graph addresses and context shapes never change. Contexts share activation
    memory and one stream; at most one forward can be pending. The backend's
    original context remains available for unsupported shapes and diagnostics.
    """

    @classmethod
    def for_backend(
        cls,
        auto_backend: Any,
        *,
        shared_inputs: dict[tuple[int, ...], torch.Tensor] | None = None,
        max_batch_size: int = 2,
        capture_bgr: bool = False,
    ) -> YoloCudaGraphs | None:
        if not is_jetson() or not bool(getattr(auto_backend, "end2end", False)):
            return None
        backend = getattr(auto_backend, "backend", auto_backend)
        engine = getattr(backend, "model", None)
        if not callable(getattr(engine, "create_execution_context_without_device_memory", None)):
            return None
        if not _camera_shapes(engine, max_batch_size):
            return None
        return cls(engine, shared_inputs=shared_inputs, max_batch_size=max_batch_size, capture_bgr=capture_bgr)

    def __init__(
        self,
        engine: Any,
        *,
        shared_inputs: dict[tuple[int, ...], torch.Tensor] | None = None,
        max_batch_size: int = 2,
        capture_bgr: bool = False,
    ) -> None:
        import tensorrt as trt

        self._engine = engine
        self._stream = torch.cuda.Stream()
        self._pending_forward: _PendingForward | None = None
        self._batches: dict[tuple[int, ...], _CapturedBatch] = {}
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        inputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
        if inputs != ["images"]:
            raise ValueError("YOLO CUDA graphs require one images input")
        # The detector engine also permits square validation inputs. Capture
        # only the installed cameras' production canvas; other shapes fall back.
        shapes = _camera_shapes(engine, max_batch_size)
        # CUDA allocations are aligned for TensorRT activation memory. Sharing
        # this allocation avoids a second full workspace for the B1/B2 switch.
        self._workspace = torch.empty(engine.device_memory_size_v2, dtype=torch.uint8, device="cuda")
        for shape in shapes:
            context = engine.create_execution_context_without_device_memory()
            if context is None or not context.set_input_shape("images", shape):
                raise RuntimeError(f"TensorRT rejected graph shape {shape}")
            context.device_memory = self._workspace.data_ptr()
            buffers = {}
            for name in names:
                tensor_shape = tuple(context.get_tensor_shape(name))
                tensor_dtype = torch.from_numpy(
                    np.empty((), dtype=trt.nptype(engine.get_tensor_dtype(name)))
                ).dtype
                shared = None if name != "images" or shared_inputs is None else shared_inputs.get(tensor_shape)
                buffers[name] = (
                    shared
                    if shared is not None and shared.dtype == tensor_dtype
                    else torch.zeros(tensor_shape, device="cuda", dtype=tensor_dtype)
                )
            for name, tensor in buffers.items():
                if not context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"TensorRT rejected graph buffer {name}")
            bgr_input = rgb = channels = None
            if capture_bgr:
                bgr_input = torch.zeros((shape[0], shape[2], shape[3], 3), dtype=torch.uint8, device="cuda")
                rgb = torch.empty(shape, dtype=torch.uint8, device="cuda")
                channels = torch.tensor([2, 1, 0], dtype=torch.long, device="cuda")

            def prepare_input():
                if bgr_input is not None:
                    torch.index_select(bgr_input.permute(0, 3, 1, 2), 1, channels, out=rgb)
                    torch.mul(rgb, 1.0 / 255.0, out=buffers["images"])

            torch.cuda.synchronize()
            with torch.cuda.stream(self._stream):
                # Flush dynamic-shape work before capture, as TensorRT requires.
                for _ in range(3):
                    prepare_input()
                    if not context.execute_async_v3(self._stream.cuda_stream):
                        raise RuntimeError("TensorRT graph warmup failed")
            self._stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._stream):
                prepare_input()
                if not context.execute_async_v3(self._stream.cuda_stream):
                    raise RuntimeError("TensorRT graph capture failed")
            self._batches[shape] = _CapturedBatch(
                context, graph, buffers["images"],
                [buffers[name] for name in sorted(names) if name != "images"],
                bgr_input, () if bgr_input is None else (rgb, channels),
            )
        if not self._batches:
            raise ValueError("YOLO engine supports neither B1 nor B2")

    def forward(self, model_input: torch.Tensor) -> list[torch.Tensor] | None:
        pending = self.launch(model_input)
        return None if pending is None else self.finish(pending)

    def launch(self, model_input: torch.Tensor) -> _PendingForward | None:
        """Queue one qualified graph forward without waiting for completion."""
        # Diagnostic-only timing. The normal production path records no events.
        self.last_gpu_execution_ms = None
        self.last_gpu_input_wait_ms = None
        captured = self._batches.get(tuple(model_input.shape))
        if captured is None or model_input.dtype != captured.model_input.dtype:
            return None
        if captured.bgr_input is not None and model_input.data_ptr() != captured.model_input.data_ptr():
            return None  # A captured conversion owns its normalized destination.
        if self._pending_forward is not None:
            raise RuntimeError("YOLO CUDA graph already has an unfinished forward")
        measure = bool(getattr(self, "measure_gpu_execution", False))
        if measure:
            self.last_gpu_completion_wait = None
        wait_started = torch.cuda.Event(enable_timing=True) if measure else None
        wait_ended = torch.cuda.Event(enable_timing=True) if measure else None
        if wait_started is not None:
            wait_started.record(self._stream)
        self._stream.wait_stream(torch.cuda.current_stream(model_input.device))
        if wait_ended is not None:
            wait_ended.record(self._stream)
        started = torch.cuda.Event(enable_timing=True) if measure else None
        ended = torch.cuda.Event(enable_timing=True) if measure else None
        with torch.cuda.stream(self._stream):
            if started is not None:
                started.record(self._stream)
            # Accept detector storage or its B1 slice without binding the graph
            # to an address that the detector can replace when its batch changes.
            if captured.model_input.data_ptr() != model_input.data_ptr():
                captured.model_input.copy_(model_input, non_blocking=True)
            captured.graph.replay()
            if ended is not None:
                ended.record(self._stream)
        pending = _PendingForward(
            outputs=captured.outputs,
            wait_started=wait_started,
            wait_ended=wait_ended,
            started=started,
            ended=ended,
            measure=measure,
        )
        self._pending_forward = pending
        return pending

    def finish(self, pending: _PendingForward) -> list[torch.Tensor]:
        """Wait for this runner's one pending graph and publish its outputs."""
        if self._pending_forward is not pending:
            raise RuntimeError("YOLO CUDA graph forward is not owned by this runner")
        completion_started = stage_marker(scheduler_detail=True) if pending.measure else None
        try:
            self._stream.synchronize()
        finally:
            self._pending_forward = None
        if completion_started is not None:
            completion_ended = stage_marker(scheduler_detail=True)
            completion_wall_ms = (
                completion_ended["wall_ns"] - completion_started["wall_ns"]
            ) / 1_000_000.0
            completion_thread_cpu_ms = (
                completion_ended["thread_cpu_ns"]
                - completion_started["thread_cpu_ns"]
            ) / 1_000_000.0
            self.last_gpu_completion_wait = {
                "wall_ms": completion_wall_ms,
                "thread_cpu_ms": completion_thread_cpu_ms,
                "off_cpu_ms": completion_wall_ms - completion_thread_cpu_ms,
                "cpu_core_start": completion_started.get("cpu_core"),
                "cpu_core_end": completion_ended.get("cpu_core"),
                "voluntary_context_switches": (
                    completion_ended.get("voluntary_context_switches", 0)
                    - completion_started.get("voluntary_context_switches", 0)
                ),
                "involuntary_context_switches": (
                    completion_ended.get("involuntary_context_switches", 0)
                    - completion_started.get("involuntary_context_switches", 0)
                ),
            }
            if (
                "sched_runqueue_wait_ns" in completion_started
                and "sched_runqueue_wait_ns" in completion_ended
            ):
                self.last_gpu_completion_wait["runqueue_wait_ms"] = (
                    completion_ended["sched_runqueue_wait_ns"]
                    - completion_started["sched_runqueue_wait_ns"]
                ) / 1_000_000.0
        if pending.wait_started is not None and pending.wait_ended is not None:
            self.last_gpu_input_wait_ms = pending.wait_started.elapsed_time(pending.wait_ended)
        if pending.started is not None and pending.ended is not None:
            self.last_gpu_execution_ms = pending.started.elapsed_time(pending.ended)
        return pending.outputs

    def input_buffer(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Return the fixed graph input when the requested production shape matches."""
        captured = self._batches.get(tuple(int(value) for value in shape))
        if captured is None or captured.model_input.dtype != dtype:
            return None
        return captured.model_input

    def input_buffers(self) -> dict[tuple[int, ...], torch.Tensor]:
        return {
            shape: captured.model_input
            for shape, captured in self._batches.items()
        }

    def bgr_input_buffer(self, shape: tuple[int, ...], *, dtype: torch.dtype) -> torch.Tensor | None:
        """Return the raw input when this graph owns detector conversion."""
        captured = self._batches.get(tuple(shape))
        if captured is None or captured.model_input.dtype != dtype:
            return None
        return captured.bgr_input

    def close(self) -> None:
        self._stream.synchronize()
        self._pending_forward = None
        for captured in self._batches.values():
            captured.graph.reset()
        self._batches.clear()
        self._workspace = None
