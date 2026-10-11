from __future__ import annotations

from pipeline.production.cameras.linux_camera_capture import gstreamer_mjpeg_pipeline


def test_mjpeg_pipeline_decodes_directly_to_bgr_without_redundant_converter() -> None:
    pipeline = gstreamer_mjpeg_pipeline(3, 1920, 1080, 30)

    assert "image/jpeg,width=1920,height=1080,framerate=30/1" in pipeline
    assert "jpegdec max-threads=4 ! video/x-raw,format=BGR !" in pipeline
    assert "videoconvert" not in pipeline
    assert "appsink drop=true max-buffers=1 sync=false" in pipeline
