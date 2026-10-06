"""Face enrollment, quality, alignment, and recognition."""

from pipeline.production.recognition.backend_ids import (
    adaface_backend_id_for_model,
    backend_id_for_name,
)

__all__ = ["adaface_backend_id_for_model", "backend_id_for_name"]
