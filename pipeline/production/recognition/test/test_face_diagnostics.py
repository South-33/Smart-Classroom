import numpy as np

from pipeline.production.recognition.face_diagnostics import measure_face_crop


def test_dark_flat_crop_keeps_native_measurements_without_admission_policy():
    crop = np.zeros((50, 60, 3), dtype=np.uint8)
    metrics = measure_face_crop(
        crop, (100, 200, 160, 250),
        np.array([[110, 210], [140, 210], [125, 230]]), (1080, 1920, 3),
    )
    assert metrics["mean_luma"] == 0
    assert metrics["laplacian_var"] == 0
    assert metrics["bbox_width"] == 60
    assert metrics["inter_eye_distance_px"] == 30
