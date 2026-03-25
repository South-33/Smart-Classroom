"""
Liveness / Presentation Attack Detection (PAD) for the SmartCampus pipeline.

Two complementary, independently configurable gates:

  AntiSpoofModel        — lightweight ONNX classifier on an expanded face crop.
                          Default model: MiniFASNetV2-SE (facenox/face-antispoof-onnx).
                          Model-agnostic: swap ONNX + adjust normalization in LivenessConfig.
                          For the higher-accuracy MobileNetV3 model (kprokofi) run:
                              python tools/export_antispoof_mn3.py
                          then set liveness.antispoof_model_path in your config.

  EmbeddingVarianceGate — tracks cosine-dissimilarity variance of AdaFace embeddings.
                          A held photo → near-identical embeddings each frame (variance ≈ 0).
                          A real face → natural micro-motion gives non-zero variance.

LivenessGate combines both: both enabled gates must pass for a face to be considered live.
Scores are median-smoothed over a configurable window to suppress single-frame noise.
Per-track state is managed internally; call evict() when a track disappears.
"""
from __future__ import annotations

import logging
import tempfile
import urllib.request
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
# Override with liveness.antispoof_model_path in config to use MN3 or any
# other compatible ONNX (input: (1,3,H,W) float32 RGB; output: (1,2) scores).
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_URL = (
    "https://github.com/facenox/face-antispoof-onnx"
    "/releases/download/v1.0.0/best_model_quantized.onnx"
)
_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "models" / "antispoof.onnx"
)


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
# ONNX anti-spoof inference wrapper
# ---------------------------------------------------------------------------

class AntiSpoofModel:
    """
    Thin ONNX Runtime wrapper for a 2-class face anti-spoofing model.

    Expected I/O (all configurable via LivenessConfig):
      Input  : (1, 3, H, W)  float32  RGB  normalised via (x/255 - mean) / std
      Output : (1, 2)        float32  [spoof_prob, live_prob]  (softmax or pre-softmax)

    Default normalization matches MiniFASNetV2-SE trained on CelebA-Spoof
    and also the kprokofi MobileNetV3 model (same training dataset statistics).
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
        _log.info("Loading anti-spoof model from %s", model_path)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=list(config.antispoof_providers),
        )
        self._input_name = self._session.get_inputs()[0].name
        self._size = config.antispoof_input_size
        self._mean = np.array(config.antispoof_mean, dtype=np.float32).reshape(3, 1, 1)
        self._std  = np.array(config.antispoof_std,  dtype=np.float32).reshape(3, 1, 1)
        self._live_idx = config.antispoof_live_index

    def score(self, face_bgr: np.ndarray) -> float:
        """Return live-class probability in [0, 1]. Higher = more likely real."""
        s = self._size
        rgb = cv2.cvtColor(
            cv2.resize(face_bgr, (s, s), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        # HWC → CHW, float32, normalise to the training distribution
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - self._mean) / self._std
        outputs = self._session.run(None, {self._input_name: tensor[np.newaxis]})
        probs = np.asarray(outputs[0]).flatten()
        # If the model already ships with softmax (outputs sum to ~1.0), use
        # them directly — re-applying softmax would distort borderline scores.
        # Fall back to softmax only for raw-logit models.
        if abs(probs.sum() - 1.0) > 0.01:
            exp = np.exp(probs - probs.max())
            probs = exp / exp.sum()
        return float(probs[self._live_idx])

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
            "Anti-spoof ONNX not found at %s — attempting download (MiniFASNetV2-SE)...",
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
            _log.info("Anti-spoof model saved to %s", _DEFAULT_MODEL_PATH)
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
        if not self._config.enabled or self._model is None:
            return LivenessResult(
                is_live=True, status="disabled",
                antispoof_score=None, variance=None, reason=None,
            )

        state = self._states.setdefault(track_id, _TrackState())
        antispoof_score: float | None = None
        antispoof_ok = True

        crop = _expanded_crop(frame, face_bbox, self._config.antispoof_bbox_expand)
        if crop is not None and crop.size > 0:
            raw = self._model.score(crop)
            q = state.antispoof_scores
            q.append(raw)
            while len(q) > self._config.antispoof_smoothing_window:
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
        if not pre.is_live and pre.reason:
            parts.append(pre.reason)
        if not final.is_live and final.reason:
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _expanded_crop(
    frame: np.ndarray,
    face_bbox: tuple[int, int, int, int],
    expand: float,
) -> np.ndarray | None:
    """
    Return a spatially expanded crop around the face bbox.
    Expansion gives the anti-spoof model context (hairline, screen edges, paper borders)
    that significantly improves detection accuracy.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = face_bbox
    fw, fh = x2 - x1, y2 - y1
    if fw <= 0 or fh <= 0:
        return None
    pad_x = int(fw * (expand - 1.0) / 2)
    pad_y = int(fh * (expand - 1.0) / 2)
    ex1, ey1, ex2, ey2 = clamp_box((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), w, h)
    if ex2 <= ex1 or ey2 <= ey1:
        return None
    return frame[ey1:ey2, ex1:ex2]
