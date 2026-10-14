from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable

import numpy as np

from pipeline.production.cameras.frame_lease import FrameLease

SLOT_STATES = frozenset({"starting", "healthy", "down"})


@dataclass(frozen=True, slots=True)
class FramePacket:
    slot_id: str
    frame_index: int
    captured_at: float
    published_at: float
    observed_period: float | None
    frame: np.ndarray
    inference_enabled: bool = True
    detector_signal: dict[str, bool | float | int | None] | None = None
    detector_frame: np.ndarray | None = None
    lease: FrameLease | None = None

    def retain(self) -> FrameLease | None:
        if self.lease is None:
            return None
        return self.lease.retain()

    def release(self) -> None:
        if self.lease is not None:
            self.lease.release()


class LatestFrameScheduler:
    """Bounded latest-frame handoff for a fixed set of camera slots."""

    def __init__(
        self,
        slot_ids: tuple[str, ...],
        nominal_fps: dict[str, float],
        *,
        clock: Callable[[], float] = time.monotonic,
        pair_rate_fraction: float = 1.0,
    ) -> None:
        if not slot_ids or len(set(slot_ids)) != len(slot_ids):
            raise ValueError("slot_ids must be unique and non-empty")
        self.slot_ids = slot_ids
        self.nominal_fps = {
            slot_id: max(1.0, float(nominal_fps.get(slot_id, 30.0)))
            for slot_id in slot_ids
        }
        self.clock = clock
        pair_rate_fraction = max(0.50, min(1.0, float(pair_rate_fraction)))
        self.target_pair_fps = min(self.nominal_fps.values()) * pair_rate_fraction
        # At the full camera rate there is no useful reason to pace dispatch:
        # the freshness requirement already waits for one new frame from every
        # healthy camera. Keep sub-1.0 pacing only as an explicit throttle.
        self._minimum_dispatch_interval = (
            0.0 if pair_rate_fraction >= 1.0 else 1.0 / self.target_pair_fps
        )
        self._last_dispatch_at: float | None = None
        self._condition = threading.Condition()
        self._latest: dict[str, FramePacket] = {}
        self._consumed_indices = {slot_id: -1 for slot_id in slot_ids}
        self._slot_states = {slot_id: "starting" for slot_id in slot_ids}
        self._ever_healthy: set[str] = set()
        self._closed = False
        self.replaced_frames = {slot_id: 0 for slot_id in slot_ids}

    def publish(self, packet: FramePacket) -> None:
        if packet.slot_id not in self._consumed_indices:
            raise KeyError(f"Unknown scheduler slot: {packet.slot_id}")
        with self._condition:
            if self._closed:
                packet.release()
                return
            previous = self._latest.get(packet.slot_id)
            if (
                previous is not None
                and previous.frame_index > self._consumed_indices[packet.slot_id]
            ):
                self.replaced_frames[packet.slot_id] += 1
                previous.release()
            self._latest[packet.slot_id] = packet
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            for slot_id, packet in self._latest.items():
                if packet.frame_index > self._consumed_indices[slot_id]:
                    packet.release()
            self._condition.notify_all()

    def latest(self, slot_id: str) -> FramePacket | None:
        with self._condition:
            return self._latest.get(slot_id)

    def has_ready_batch(self) -> bool:
        """Return whether fresh camera work is ready without consuming it."""
        with self._condition:
            return bool(self._dispatch_ready())

    def peek_batch(self) -> list[FramePacket]:
        """Return the current dispatchable pair without consuming it.

        The returned packet objects keep their separately-owned prepared detector
        arrays alive for speculative model input. Native camera-ring ownership is
        unchanged: callers must not use ``packet.frame`` after a packet has been
        replaced unless they retain its lease themselves.
        """
        with self._condition:
            ready = self._dispatch_ready()
            return [self._latest[slot_id] for slot_id in ready]

    def has_waiting_frame(self) -> bool:
        """Return whether any fresh camera frame is waiting for dispatch."""
        with self._condition:
            return bool(self._ready())

    def has_nominal_slack(self, minimum_seconds: float) -> bool:
        """Return whether bounded ancillary work can fit before the next camera tick.

        A missing fresh pair is not, by itself, useful slack. Near 30 FPS the next
        pair can be only a few milliseconds away, so starting a longer GPU call in
        that gap turns deferred work into camera backlog. Use the nominal period as
        a conservative deadline and still fail closed whenever a fresh pair is
        already ready.
        """
        required = max(0.0, float(minimum_seconds))
        with self._condition:
            # If even one fresh camera frame is already waiting, the peer can
            # complete the pair at any moment. Do not start non-preemptible
            # ancillary GPU work in that window.
            if self._ready():
                return False
            if self._last_dispatch_at is None:
                return True
            nominal_period = 1.0 / min(self.nominal_fps.values())
            remaining = self._last_dispatch_at + nominal_period - self.clock()
            return remaining >= required

    def set_slot_state(self, slot_id: str, state: str) -> None:
        if slot_id not in self._slot_states:
            raise KeyError(f"Unknown scheduler slot: {slot_id}")
        if state not in SLOT_STATES:
            raise ValueError(f"Unsupported scheduler slot state: {state}")
        with self._condition:
            self._slot_states[slot_id] = state
            if state == "healthy":
                self._ever_healthy.add(slot_id)
            elif state == "down":
                # A leased packet can be waiting for a pair while the other
                # camera is starting. Once this slot is explicitly down, that
                # packet is no longer dispatchable; release it so the camera
                # reader is not pinned forever behind an obsolete frame.
                pending = self._latest.get(slot_id)
                if (
                    pending is not None
                    and pending.frame_index > self._consumed_indices[slot_id]
                ):
                    pending.release()
                    self._latest.pop(slot_id, None)
            self._condition.notify_all()

    def slot_states(self) -> dict[str, str]:
        with self._condition:
            return dict(self._slot_states)

    def _ready(self) -> list[str]:
        return [
            slot_id
            for slot_id in self.slot_ids
            if (
                slot_id in self._latest
                and self._latest[slot_id].frame_index > self._consumed_indices[slot_id]
            )
        ]

    def _dispatch_ready(self) -> list[str]:
        required = (
            list(self.slot_ids)
            if len(self._ever_healthy) != len(self.slot_ids)
            else [
                slot_id
                for slot_id in self.slot_ids
                if self._slot_states[slot_id] != "down"
            ]
        )
        ready = self._ready()
        if not required:
            return []
        if all(slot_id in ready for slot_id in required):
            return [slot_id for slot_id in self.slot_ids if slot_id in required]
        return []

    def next_batch(
        self,
        *,
        stop_event: threading.Event,
        idle_poll_seconds: float = 0.25,
    ) -> tuple[list[FramePacket], float]:
        wait_started = self.clock()
        with self._condition:
            while not self._closed and not stop_event.is_set():
                awakened = self._condition.wait_for(
                    lambda: bool(self._dispatch_ready()) or self._closed or stop_event.is_set(),
                    timeout=max(0.01, idle_poll_seconds),
                )
                if self._closed or stop_event.is_set():
                    return [], 0.0
                if not awakened:
                    return [], 0.0

                ready = self._dispatch_ready()
                if not ready:
                    continue
                now = self.clock()
                delay = (
                    0.0
                    if self._last_dispatch_at is None
                    else self._last_dispatch_at + self._minimum_dispatch_interval - now
                )
                if delay > 0.0:
                    # Ignore camera notifications until the pacing deadline;
                    # newer frames still replace the pending slot.
                    self._condition.wait_for(
                        lambda: self._closed or stop_event.is_set(),
                        timeout=delay,
                    )
                    # Camera health may have changed while pacing. Re-evaluate
                    # the required set before consuming anything.
                    continue

                packets = [self._latest[slot_id] for slot_id in ready]
                for packet in packets:
                    self._consumed_indices[packet.slot_id] = packet.frame_index
                self._last_dispatch_at = self.clock()
                return packets, max(0.0, self.clock() - wait_started)
            return [], 0.0
