from smartcampus.runtime.remote_protocol import STREAM_HEADER, STREAM_MAGIC, STREAM_VERSION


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
