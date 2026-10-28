from ui.dashboard.server.protocol import (
    STREAM_HEADER,
    STREAM_MAGIC,
    STREAM_VERSION,
    VIDEO_PACKET_FRAGMENT,
    VIDEO_STREAM_HEADER,
    VIDEO_STREAM_MAGIC,
    VIDEO_STREAM_VERSION,
)


def test_preview_stream_v2_round_trip_includes_server_source_age():
    payload = STREAM_HEADER.pack(
        STREAM_MAGIC,
        STREAM_VERSION,
        12,
        34,
        56,
        78,
        9_500_000,
        1234,
    )

    assert STREAM_HEADER.unpack(payload) == (
        STREAM_MAGIC,
        2,
        12,
        34,
        56,
        78,
        9_500_000,
        1234,
    )


def test_video_stream_v1_round_trip_includes_fragment_frame_count():
    payload = VIDEO_STREAM_HEADER.pack(
        VIDEO_STREAM_MAGIC,
        VIDEO_STREAM_VERSION,
        VIDEO_PACKET_FRAGMENT,
        12,
        34,
        56,
        9_500_000,
        15,
        1234,
    )

    assert VIDEO_STREAM_HEADER.unpack(payload) == (
        VIDEO_STREAM_MAGIC,
        1,
        VIDEO_PACKET_FRAGMENT,
        12,
        34,
        56,
        9_500_000,
        15,
        1234,
    )
