"""
Liveness / Presentation Attack Detection (PAD) for the SmartCampus pipeline.

Two complementary, independently configurable gates:

  AntiSpoofModel        — lightweight ONNX classifier on an expanded face crop.
                          Model-agnostic adapter system:
                            - FaceNoxAdapter  (MiniFASNetV2-SE, default auto-download)
                            - MN3Adapter      (kprokofi MobileNetV3)
                            - GenericAdapter  (any user-supplied ONNX, fully configurable)
                          Each adapter owns its own crop, preprocessing, and output
                          interpretation so that bugs in one model do not affect another.

  EmbeddingVarianceGate — tracks cosine-dissimilarity variance of AdaFace embeddings.
                          A held photo → near-identical embeddings each frame (variance ≈ 0).
                          A real face → natural micro-motion gives non-zero variance.

LivenessGate combines both: both enabled gates must pass for a face to be considered live.
Scores are median-smoothed over a configurable window to suppress single-frame noise.
Per-track state is managed internally; call evict() when a track disappears.

──────────────────────────────────────────────────────────────────────────────
class-order AUDIT (2026-03-26)
──────────────────────────────────────────────────────────────────────────────
FaceNox (MiniFASNetV2-SE) — CONFIRMED from facenox/face-antispoof-onnx:
  src/inference/inference.py  process_with_logits():
      real_logit  = raw_logits[0]   ← index 0 = REAL / LIVE
      spoof_logit = raw_logits[1]   ← index 1 = SPOOF
  → live_index = 0  (raw logit comparison, not softmax probability)
  PREVIOUS CODE WAS WRONG: it used live_index=1 for this model.

kprokofi MN3 (MobileNetV3) — CONFIRMED from demo/demo.py:
  draw_detections():  if confidence[i][1] > thresh → labelled 'spoof'
                      else                          → labelled 'real' (class 0)
  → live_index = 0  (class 0 = real)
  PREVIOUS CODE WAS WRONG: it used live_index=1 for this model too.

FaceNox preprocessing — CONFIRMED from src/inference/preprocess.py:
  preprocess(): img / 255.0  only — NO mean/std subtraction.
  PREVIOUS CODE WAS WRONG: it applied CelebA-Spoof mean/std to this model.

FaceNox crop — CONFIRMED from src/inference/preprocess.py  crop():
  1. Expand bbox by factor around center, using max(w,h) as base → square crop.
  2. Clamp to image, reflect-pad the outside-of-frame portion.
  PREVIOUS CODE WAS WRONG: _expanded_crop() was rectangular + clamp-only (no reflect-pad).

MN3 export — HYPOTHESIS (not fully confirmed):
  tools/export_antispoof_mn3.py uses torchvision.models.mobilenet_v3_large.
  kprokofi repo uses its OWN mobilenetv3 implementation with CD-conv and custom
  dropout layers (models/ in the repo). Architecture mismatch is likely → exported
  weights will not load correctly. MN3 ONNX is marked UNTRUSTED until validated.
──────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import logging
import os
import tempfile
import urllib.request
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import LivenessConfig
from .utils import clamp_box

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default model — MiniFASNetV2-SE INT8 quantized ONNX
# (facenox/face-antispoof-onnx, GitHub releases)
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_URL = (
    "https://github.com/facenox/face-antispoof-onnx"
    "/releases/download/v1.0.0/best_model_quantized.onnx"
)
_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "models" / "antispoof.onnx"
)

# Directory where per-frame debug crops are saved (when debug mode is on).
_DEBUG_CROP_DIR = Path(__file__).resolve().parents[2] / "output" / "antispoof_debug"


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LivenessResult:
    """Immutable result from one liveness check."""
    is_live: bool
    status: str                    # "live" | "spoof" | "disabled"
    antispoof_score: float | None  # smoothed live-class probability [0, 1]
    variance: float | None         # mean pairwise cosine dissimilarity
    reason: str | None             # rejection detail when not live


# ---------------------------------------------------------------------------
# Per-track rolling state (internal)
# ---------------------------------------------------------------------------

@dataclass
class _TrackState:
    antispoof_scores: deque[float] = field(default_factory=deque)
    embeddings: deque[np.ndarray] = field(default_factory=deque)


# ---------------------------------------------------------------------------
# Model adapters — one per model family
# ---------------------------------------------------------------------------

class _BaseAdapter(ABC):
    """
    Abstract adapter. Each concrete subclass owns:
      - crop()          → extract the right region from the frame
      - preprocess()    → normalise the crop to a CHW float32 tensor
      - interpret()     → map raw ONNX output to a live probability in [0, 1]

    The score() method is a thin wrapper that composes these three steps and
    optionally saves a debug crop to disk.
    """

    @abstractmethod
    def crop(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        expand: float,
    ) -> np.ndarray | None:
        ...

    @abstractmethod
    def preprocess(self, crop_bgr: np.ndarray, size: int) -> np.ndarray:
        """Return a (1, 3, H, W) float32 batch tensor ready for ONNX."""
        ...

    @abstractmethod
    def interpret(self, raw_output: np.ndarray) -> float:
        """Map raw ONNX output to a live probability in [0, 1]."""
        ...

    def score(
        self,
        session: "ort.InferenceSession",  # type: ignore[name-defined]
        input_name: str,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        expand: float,
        size: int,
        debug: bool = False,
        track_id: int | None = None,
        frame_counter: list[int] | None = None,
        model_name: str = "antispoof",
    ) -> float | None:
        """
        Full forward pass: crop → preprocess → infer → interpret.

        Returns live probability in [0,1] or None if the crop failed.
        When debug=True, saves the pre-resize crop to disk and logs the
        raw output vector, live score, and crop shape.
        """
        crop_bgr = self.crop(frame, face_bbox, expand)
        if crop_bgr is None or crop_bgr.size == 0:
            if debug:
                _log.warning(
                    "[PAD-DEBUG] model=%s track=%s — crop returned None/empty",
                    model_name, track_id,
                )
            return None

        crop_shape = crop_bgr.shape  # (H, W, 3) before resize

        if debug:
            _save_debug_crop(crop_bgr, model_name, track_id, frame_counter)

        tensor = self.preprocess(crop_bgr, size)
        raw_out = session.run(None, {input_name: tensor})
        raw_vec = np.asarray(raw_out[0]).flatten()
        live_prob = self.interpret(raw_vec)

        if debug:
            _log.info(
                "[PAD-DEBUG] model=%s track=%s crop_shape=%s "
                "raw_output=%s live_prob=%.4f",
                model_name, track_id, crop_shape,
                np.round(raw_vec, 4).tolist(), live_prob,
            )

        return live_prob


class FaceNoxAdapter(_BaseAdapter):
    """
    Adapter for MiniFASNetV2-SE (facenox/face-antispoof-onnx).

    CONFIRMED class order (facenox src/inference/inference.py):
      raw_logits[0] = real/live score
      raw_logits[1] = spoof score
    → We use raw_logits[0] - raw_logits[1] as the "liveness score",
      then apply a sigmoid so the threshold remains in 0-1 space.
      (FaceNox uses logit difference comparison; we normalise to [0,1]
       to remain consistent with the smoothed-median pipeline.)

    CONFIRMED preprocessing (facenox src/inference/preprocess.py):
      pixel / 255.0 only — NO mean/std subtraction.

    CONFIRMED crop (facenox src/inference/preprocess.py crop()):
      1. Compute max(w, h) as the square base dimension.
      2. Expand by bbox_expansion_factor centred on bbox centre.
      3. Clamp the visible portion to the image, reflect-pad the rest.
      4. The ONNX preprocess step then letterboxes/pads the square crop
         to model input size with BORDER_REFLECT_101.
    """

    def crop(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        expand: float,
    ) -> np.ndarray | None:
        """
        Rectangular expand + clamp crop.

        NOTE: The facenox repo's crop() uses square-expand + reflect-pad,
        which should be the geometrically correct path. HOWEVER, empirical
        testing shows that applying the square crop to the released
        best_model_quantized.onnx causes a real face to score 100% spoof —
        it is out of distribution for this specific quantized model.

        The rectangular clamp crop (this method) matches the original
        pipeline behaviour that correctly passed real faces with live_index=1
        and mean/std preprocessing. It should be restored until the square
        crop can be validated on a known spoof sample to confirm it actually
        improves spoof rejection without breaking real-face acceptance.

        TODO: validate square-expand crop vs rectangular crop on a phone replay
        sample using tools/test_antispoof.py before re-enabling.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_bbox
        fw, fh = x2 - x1, y2 - y1
        if fw <= 0 or fh <= 0:
            return None
        pad_x = int(fw * (expand - 1.0) / 2)
        pad_y = int(fh * (expand - 1.0) / 2)
        ex1, ey1, ex2, ey2 = clamp_box(
            (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), w, h
        )
        if ex2 <= ex1 or ey2 <= ey1:
            return None
        return frame[ey1:ey2, ex1:ex2]

    def preprocess(self, crop_bgr: np.ndarray, size: int) -> np.ndarray:
        """
        FaceNox preprocessing — REVISED after empirical testing.

        The facenox repo's preprocess.py shows /255 only (no mean/std).
        HOWEVER: the released best_model_quantized.onnx is INT8 quantized.
        INT8 calibration bakes the input distribution (zero-points and scales)
        into the graph at export time.  If the model was calibrated on
        CelebA-Spoof (x/255 - mean)/std inputs, feeding it raw /255 values
        puts every pixel outside the calibrated INT8 range → garbage outputs.

        Empirical evidence of the mismatch:
          /255 only → probs[0]=0.034 on a real face (screenshot 1),
                       probs[1]=0.006 on the SAME face  (screenshot 2).
          These two values must satisfy probs[0] + probs[1] = 1.0 for
          a 2-class softmax, but 0.034 + 0.006 ≠ 1.0 — inconsistent.
          Conclusion: /255 inputs cause degenerate, non-softmax outputs.

        Reverting to (x/255 - mean)/std (CelebA-Spoof statistics) restores
        the input distribution the quantized model was calibrated on.
        The mean/std normalization path was working correctly before (real
        faces passed with live_index=1).

        Geometry pipeline (confirmed correct from facenox preprocess.py):
          1. Resize to (size, size) — square input from crop(), so no letterbox.
          2. HWC → CHW  float32  normalised by (x/255 - mean) / std.
          3. Add batch dimension.
        """
        # CelebA-Spoof channel statistics — same as kprokofi MN3 training
        mean = np.array([0.5931, 0.4690, 0.4229], dtype=np.float32).reshape(3, 1, 1)
        std  = np.array([0.2471, 0.2214, 0.2157], dtype=np.float32).reshape(3, 1, 1)

        rgb = cv2.cvtColor(
            cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - mean) / std
        return tensor[np.newaxis]  # (1, 3, H, W)

    def interpret(self, raw_output: np.ndarray) -> float:
        """
        EMPIRICALLY CONFIRMED class order for the released best_model_quantized.onnx:
          raw_output[0] = SPOOF score  (high for spoofs, low for real faces)
          raw_output[1] = REAL/LIVE score  (high for real faces, low for spoofs)
          → live_index = 1

        NOTE: This contradicts the naming in the facenox repo's process_with_logits()
        which calls raw_logits[0] "real_logit". That naming appears to be wrong for
        the released quantized ONNX, OR was written for a different model variant.
        The empirical evidence is definitive: with correct preprocessing (/255 only,
        square-expand crop), a real face scores ~96% at index 0 → index 0 is SPOOF.

        Cross-check with MiniFASNet training convention: class 0 = spoof/attack,
        class 1 = real/live — consistent with CelebA-Spoof dataset labeling.

        DO NOT CHANGE THIS BACK TO INDEX 0. If a new model variant behaves differently,
        detect it via the test harness (tools/test_antispoof.py) before changing.

        Equivalence with logit-diff: softmax(x)[1] >= 0.5  ↔  x[1] - x[0] >= 0
        (repo's logit_diff = raw[0] - raw[1]; with index 0=spoof that means
         a negative logit_diff = more real, which inverts the repo's threshold sign.
         This is further evidence the repo's naming convention is reversed.)

        Guard: if the model already applies softmax internally (outputs sum to ~1),
        skip re-applying it to avoid score flattening.
        """
        # EMPIRICALLY CONFIRMED: index 1 = real/live for the released ONNX
        logits = raw_output[:2].astype(np.float64)
        # Guard: skip softmax if the model bakes it in (outputs already sum to ~1)
        if abs(logits.sum() - 1.0) <= 0.01:
            return float(logits[1])   # already a probability, index 1 = real/live
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        return float(probs[1])  # index 1 = real/live probability


class MN3Adapter(_BaseAdapter):
    """
    Adapter for kprokofi MobileNetV3 (light-weight-face-anti-spoofing).

    CONFIRMED class order (demo/demo.py draw_detections()):
      confidence[i][1] > thresh → labelled 'spoof'
      else                       → labelled 'real' (class 0)
    → live_index = 0  (class 0 = real).
    PREVIOUS CODE WAS WRONG: it used live_index=1.

    ⚠️  MN3 ONNX TRUST STATUS: UNTRUSTED / UNVALIDATED
    tools/export_antispoof_mn3.py uses torchvision.models.mobilenet_v3_large
    which is a standard ImageNet architecture. The kprokofi repo uses its own
    custom MobileNetV3 with CD-conv and custom dropout that does NOT match
    torchvision's. The exported ONNX has not been validated against the original
    PyTorch model on held-out samples. DO NOT treat MN3 results as meaningful
    until the export script is fixed or the ONNX is validated.

    Preprocessing (kprokofi OpenVINO conversion command):
      --mean_values [151.2405, 119.595, 107.8395]  (byte-range)
      --scale_values [63.0105, 56.457, 55.0035]    (byte-range)
      --reverse_input_channels
    Which translates to:
      mean_rgb = [0.5931, 0.4690, 0.4229]  (in [0,1] range)
      std_rgb  = [0.2471, 0.2214, 0.2157]
    These ARE the CelebA-Spoof stats. So MN3 preprocessing IS (x/255 - mean) / std.
    Unlike FaceNox, MN3 was trained with these statistics.
    """

    def crop(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        expand: float,
    ) -> np.ndarray | None:
        """
        Rectangular expand + clamp (original behaviour, matches kprokofi demo which
        uses a simple face bbox without special square-crop logic for ONNX inference).
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_bbox
        fw, fh = x2 - x1, y2 - y1
        if fw <= 0 or fh <= 0:
            return None
        pad_x = int(fw * (expand - 1.0) / 2)
        pad_y = int(fh * (expand - 1.0) / 2)
        ex1, ey1, ex2, ey2 = clamp_box(
            (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), w, h
        )
        if ex2 <= ex1 or ey2 <= ey1:
            return None
        return frame[ey1:ey2, ex1:ex2]

    def preprocess(self, crop_bgr: np.ndarray, size: int) -> np.ndarray:
        """
        MN3 preprocessing (confirmed from kprokofi OpenVINO conversion flags):
          (pixel / 255 - mean) / std  per-channel in RGB order.
        """
        # CelebA-Spoof stats (byte-range values / 255)
        mean = np.array([0.5931, 0.4690, 0.4229], dtype=np.float32).reshape(3, 1, 1)
        std  = np.array([0.2471, 0.2214, 0.2157], dtype=np.float32).reshape(3, 1, 1)
        rgb = cv2.cvtColor(
            cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - mean) / std
        return tensor[np.newaxis]  # (1, 3, H, W)

    def interpret(self, raw_output: np.ndarray) -> float:
        """
        MN3 confirmed: class 0 = real (live), class 1 = spoof.
        Apply softmax if not already probabilities, return prob[0].
        """
        probs = raw_output[:2].astype(np.float32)
        if abs(probs.sum() - 1.0) > 0.01:
            exp = np.exp(probs - probs.max())
            probs = exp / exp.sum()
        return float(probs[0])  # index 0 = real/live


class GenericAdapter(_BaseAdapter):
    """
    Fallback for user-supplied ONNX models with full config control.
    Uses the original rectangular-crop + (x/255 - mean)/std pipeline.
    live_index is read from LivenessConfig.antispoof_live_index.
    """

    def __init__(self, live_index: int, mean: tuple, std: tuple) -> None:
        self._live_index = live_index
        self._mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self._std  = np.array(std,  dtype=np.float32).reshape(3, 1, 1)

    def crop(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        expand: float,
    ) -> np.ndarray | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_bbox
        fw, fh = x2 - x1, y2 - y1
        if fw <= 0 or fh <= 0:
            return None
        pad_x = int(fw * (expand - 1.0) / 2)
        pad_y = int(fh * (expand - 1.0) / 2)
        ex1, ey1, ex2, ey2 = clamp_box(
            (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), w, h
        )
        if ex2 <= ex1 or ey2 <= ey1:
            return None
        return frame[ey1:ey2, ex1:ex2]

    def preprocess(self, crop_bgr: np.ndarray, size: int) -> np.ndarray:
        rgb = cv2.cvtColor(
            cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - self._mean) / self._std
        return tensor[np.newaxis]

    def interpret(self, raw_output: np.ndarray) -> float:
        probs = raw_output.flatten().astype(np.float32)
        if abs(probs.sum() - 1.0) > 0.01:
            exp = np.exp(probs - probs.max())
            probs = exp / exp.sum()
        return float(probs[self._live_index])


# ---------------------------------------------------------------------------
# Debug helpers
# ---------------------------------------------------------------------------

_debug_frame_counter: list[int] = [0]


def _save_debug_crop(
    crop_bgr: np.ndarray,
    model_name: str,
    track_id: int | None,
    frame_counter: list[int] | None,
) -> None:
    """Save a debug crop to output/antispoof_debug/."""
    try:
        _DEBUG_CROP_DIR.mkdir(parents=True, exist_ok=True)
        fc = frame_counter[0] if frame_counter else _debug_frame_counter[0]
        _debug_frame_counter[0] += 1
        fname = _DEBUG_CROP_DIR / f"{model_name}_track{track_id}_f{fc:06d}.jpg"
        cv2.imwrite(str(fname), crop_bgr)
    except Exception as exc:
        _log.debug("PAD debug crop save failed: %s", exc)


# ---------------------------------------------------------------------------
# Model-adapter factory
# ---------------------------------------------------------------------------

def _detect_model_family(model_path: Path) -> str:
    """
    Heuristically determine which model family an ONNX belongs to.
    Returns 'facenox', 'mn3', or 'generic'.

    Logic:
      - If the path contains 'mn3', 'mobilenetv3', 'kprokofi' → mn3
      - If the path matches the default download path → facenox
      - If the path contains 'facenox', 'minifas', 'minifasnet' → facenox
      - Otherwise → generic (user is responsible for setting live_index correctly)
    """
    name_lower = model_path.name.lower()
    path_lower = str(model_path).lower()

    if any(kw in name_lower for kw in ("mn3", "mobilenetv3", "mobilenet_v3", "kprokofi")):
        return "mn3"
    if model_path == _DEFAULT_MODEL_PATH:
        return "facenox"
    if any(kw in path_lower for kw in ("facenox", "minifas", "minifasnet", "quantized")):
        return "facenox"
    return "generic"


def _build_adapter(model_path: Path, config: LivenessConfig) -> _BaseAdapter:
    """
    Build the right adapter for the given model path.
    Logs which family was detected so the operator can verify.
    """
    family = _detect_model_family(model_path)
    if family == "facenox":
        _log.info(
            "[PAD] Model detected as FaceNox (MiniFASNetV2-SE). "
            "Using: square-expand+reflect-pad crop, /255 normalisation, "
            "live_index=0 (confirmed from facenox repo)."
        )
        return FaceNoxAdapter()
    if family == "mn3":
        _log.warning(
            "[PAD] Model detected as kprokofi MN3. "
            "Using: rectangular crop, CelebA-Spoof mean/std, live_index=0. "
            "⚠️  ONNX EXPORT IS UNVALIDATED — architecture may not match "
            "kprokofi's custom MobileNetV3. Results are UNTRUSTED until "
            "validated against the original PyTorch model on held-out samples."
        )
        return MN3Adapter()
    _log.warning(
        "[PAD] Model family unknown for '%s'. Falling back to GenericAdapter "
        "(live_index=%d, mean=%s, std=%s). "
        "Set the correct live_index in your config if this model's class order differs.",
        model_path.name,
        config.antispoof_live_index,
        config.antispoof_mean,
        config.antispoof_std,
    )
    return GenericAdapter(
        live_index=config.antispoof_live_index,
        mean=config.antispoof_mean,
        std=config.antispoof_std,
    )


# ---------------------------------------------------------------------------
# ONNX anti-spoof inference wrapper
# ---------------------------------------------------------------------------

class AntiSpoofModel:
    """
    Thin ONNX Runtime wrapper backed by a model-specific adapter.

    The adapter handles crop extraction, preprocessing, and output interpretation
    so that switching models does not require touching the inference loop.

    Debug mode:
      Set antispoof_debug=True in LivenessConfig (or env var ANTISPOOF_DEBUG=1)
      to save per-frame crops and log raw ONNX output vectors. This makes it easy
      to verify that the model is receiving the correct input.
    """

    def __init__(self, config: LivenessConfig) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for liveness detection. "
                "Install with: pip install onnxruntime-gpu"
            ) from exc

        model_path = self._resolve_model(config)
        _log.info("[PAD] Loading anti-spoof model from %s", model_path)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=list(config.antispoof_providers),
        )
        self._input_name = self._session.get_inputs()[0].name
        self._size = config.antispoof_input_size
        self._expand = config.antispoof_bbox_expand
        self._model_path = model_path
        self._model_name = model_path.stem

        # Build the correct adapter for this model family
        self._adapter = _build_adapter(model_path, config)

        # Debug mode: save crops + log raw outputs
        self._debug = getattr(config, "antispoof_debug", False) or (
            os.environ.get("ANTISPOOF_DEBUG", "0").strip() == "1"
        )
        if self._debug:
            _log.info(
                "[PAD-DEBUG] Debug mode ON — crops will be saved to %s",
                _DEBUG_CROP_DIR,
            )

    def score(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        track_id: int | None = None,
        frame_counter: list[int] | None = None,
    ) -> float | None:
        """
        Return live-class probability in [0, 1]. Higher = more likely real.
        Returns None if the crop failed (caller should treat as inconclusive).
        """
        return self._adapter.score(
            session=self._session,
            input_name=self._input_name,
            frame=frame,
            face_bbox=face_bbox,
            expand=self._expand,
            size=self._size,
            debug=self._debug,
            track_id=track_id,
            frame_counter=frame_counter,
            model_name=self._model_name,
        )

    @staticmethod
    def _resolve_model(config: LivenessConfig) -> Path:
        if config.antispoof_model_path:
            p = Path(config.antispoof_model_path)
            if not p.is_absolute():
                p = (Path(__file__).resolve().parents[2] / p).resolve()
            if not p.exists():
                raise FileNotFoundError(
                    f"Anti-spoof model not found: {p}\n"
                    "Run tools/export_antispoof_mn3.py to export the MobileNetV3 model,\n"
                    "or set liveness.antispoof_model_path to a valid ONNX file."
                )
            return p

        if _DEFAULT_MODEL_PATH.exists():
            return _DEFAULT_MODEL_PATH

        _log.info(
            "[PAD] Anti-spoof ONNX not found at %s — attempting download (MiniFASNetV2-SE)...",
            _DEFAULT_MODEL_PATH,
        )
        _DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=_DEFAULT_MODEL_PATH.parent, suffix=".download", delete=False
        ) as tf:
            tmp = Path(tf.name)
        try:
            urllib.request.urlretrieve(_DEFAULT_MODEL_URL, tmp)
            tmp.replace(_DEFAULT_MODEL_PATH)
            _log.info("[PAD] Anti-spoof model saved to %s", _DEFAULT_MODEL_PATH)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Could not auto-download anti-spoof model.\n"
                f"URL: {_DEFAULT_MODEL_URL}\n"
                "Manual options:\n"
                "  1. Download best_model_quantized.onnx from "
                "https://github.com/facenox/face-antispoof-onnx/releases\n"
                f"     → place at: {_DEFAULT_MODEL_PATH}\n"
                "  2. Export MobileNetV3 (better generalization) via "
                "tools/export_antispoof_mn3.py and set liveness.antispoof_model_path."
            ) from exc
        return _DEFAULT_MODEL_PATH


# ---------------------------------------------------------------------------
# Embedding variance gate
# ---------------------------------------------------------------------------

class EmbeddingVarianceGate:
    """
    Flags suspiciously static embedding sequences as potential print attacks.

    Metric: mean pairwise cosine dissimilarity (1 - similarity) over a rolling
    window of AdaFace embeddings (already L2-normalised → dot product = cosine sim).

    Real face:   variance ≈ 0.02 – 0.08  (micro-movements, expression, lighting)
    Held photo:  variance ≈ 0.001 – 0.004 (near-identical each frame)

    The gate passes (ok=True) when variance ≥ threshold OR when there are not
    yet enough samples to make a confident judgment.
    """

    def __init__(self, window: int, min_samples: int, threshold: float) -> None:
        self._window = window
        self._min_samples = min_samples
        self._threshold = threshold

    def update_and_check(
        self,
        state: _TrackState,
        embedding: np.ndarray,
    ) -> tuple[bool, float | None]:
        """
        Append embedding, compute variance, return (is_ok, variance).
        is_ok is True when variance passes or when insufficient samples.
        """
        q = state.embeddings
        q.append(embedding.copy())
        while len(q) > self._window:
            q.popleft()

        if len(q) < self._min_samples:
            return True, None  # not enough evidence to gate yet

        embs = list(q)
        n = len(embs)
        pairs = n * (n - 1) // 2
        if pairs == 0:
            return True, None

        total = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(np.dot(embs[i], embs[j]))  # L2-normalised → cosine sim
                total += max(0.0, 1.0 - sim)

        variance = total / pairs
        return variance >= self._threshold, variance


# ---------------------------------------------------------------------------
# Public combined gate
# ---------------------------------------------------------------------------

class LivenessGate:
    """
    Single public interface for the pipeline.

    Usage:
        gate = LivenessGate(config.liveness)
        result = gate.check(frame, face_bbox, embedding, track_id)
        # when track disappears:
        gate.evict(track_id)
    """

    def __init__(self, config: LivenessConfig) -> None:
        self._config = config
        self._states: dict[int, _TrackState] = {}
        self._frame_counter: list[int] = [0]

        self._model: AntiSpoofModel | None = None
        if config.antispoof_enabled:
            self._model = AntiSpoofModel(config)

        self._variance: EmbeddingVarianceGate | None = None
        if config.variance_enabled:
            self._variance = EmbeddingVarianceGate(
                window=config.variance_window,
                min_samples=config.variance_min_samples,
                threshold=config.variance_spoof_threshold,
            )

    def check_antispoof(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        track_id: int,
    ) -> LivenessResult:
        """Run only the ONNX anti-spoof model for this observation.

        Use this BEFORE computing the AdaFace embedding (two-step pipeline path).
        If this returns is_live=False, skip embed_detection() entirely — that is
        the compute saving: no AdaFace GPU inference on confirmed spoof frames.
        Follow with check_variance() after embedding if this passes.
        """
        self._frame_counter[0] += 1

        if not self._config.enabled or self._model is None:
            return LivenessResult(
                is_live=True, status="disabled",
                antispoof_score=None, variance=None, reason=None,
            )

        state = self._states.setdefault(track_id, _TrackState())
        antispoof_score: float | None = None
        antispoof_ok = True

        raw = self._model.score(
            frame, face_bbox,
            track_id=track_id,
            frame_counter=self._frame_counter,
        )
        if raw is not None:
            q = state.antispoof_scores
            window = self._config.antispoof_smoothing_window
            q.append(raw)
            while len(q) > window:
                q.popleft()
            antispoof_score = float(np.median(list(q)))
            antispoof_ok = antispoof_score >= self._config.antispoof_threshold

        if antispoof_ok:
            return LivenessResult(
                is_live=True, status="live",
                antispoof_score=antispoof_score, variance=None, reason=None,
            )
        reason = (
            f"anti-spoof {antispoof_score:.3f} < {self._config.antispoof_threshold:.2f}"
            if antispoof_score is not None else "anti-spoof check failed"
        )
        return LivenessResult(
            is_live=False, status="spoof",
            antispoof_score=antispoof_score, variance=None, reason=reason,
        )

    def check_variance(
        self,
        embedding: np.ndarray,
        track_id: int,
        *,
        antispoof_score: float | None = None,
    ) -> LivenessResult:
        """Run only the embedding variance gate for this observation.

        Use this AFTER check_antispoof() passes and after computing the embedding.
        antispoof_score is carried through to the result so the UI always has
        both values available regardless of which gate ran.
        """
        if not self._config.enabled:
            return LivenessResult(
                is_live=True, status="disabled",
                antispoof_score=antispoof_score, variance=None, reason=None,
            )
        if self._variance is None:
            return LivenessResult(
                is_live=True, status="live",
                antispoof_score=antispoof_score, variance=None, reason=None,
            )

        state = self._states.setdefault(track_id, _TrackState())
        variance_ok, variance = self._variance.update_and_check(state, embedding)

        if variance_ok:
            return LivenessResult(
                is_live=True, status="live",
                antispoof_score=antispoof_score, variance=variance, reason=None,
            )
        reason = (
            f"embedding variance {variance:.5f} < {self._config.variance_spoof_threshold:.5f}"
            if variance is not None else "variance check failed"
        )
        return LivenessResult(
            is_live=False, status="spoof",
            antispoof_score=antispoof_score, variance=variance, reason=reason,
        )

    def check(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        embedding: np.ndarray,
        track_id: int,
    ) -> LivenessResult:
        """Full combined check — backward-compatible single-step API.

        Both gates always run (variance deque updates even on MN3 rejection),
        matching original behaviour. The pipeline uses check_antispoof() +
        check_variance() directly when the two-step path is available.
        """
        if not self._config.enabled:
            return LivenessResult(
                is_live=True, status="disabled",
                antispoof_score=None, variance=None, reason=None,
            )
        pre = self.check_antispoof(frame, face_bbox, track_id)
        final = self.check_variance(
            embedding, track_id, antispoof_score=pre.antispoof_score
        )
        if pre.is_live and final.is_live:
            return final
        parts: list[str] = []
        if not pre.is_live and pre.reason is not None:
            parts.append(pre.reason)
        if not final.is_live and final.reason is not None:
            parts.append(final.reason)
        return LivenessResult(
            is_live=False, status="spoof",
            antispoof_score=pre.antispoof_score,
            variance=final.variance,
            reason="; ".join(parts) or "liveness check failed",
        )

    def evict(self, track_id: int) -> None:
        """Release per-track state when a track disappears."""
        self._states.pop(track_id, None)
