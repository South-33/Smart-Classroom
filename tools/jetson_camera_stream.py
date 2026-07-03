from __future__ import annotations

import argparse
import html
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2


class SharedFrame:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.status: dict[str, Any] = {
            "frames": 0,
            "fps": 0.0,
            "source": "",
            "last_error": "",
        }


def _open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source, cv2.CAP_GSTREAMER)


def capture_loop(shared: SharedFrame, source: str, width: int, height: int, jpeg_quality: int) -> None:
    with shared.lock:
        shared.status["source"] = source

    cap = _open_capture(source)
    if source.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    last_window = time.monotonic()
    frames_in_window = 0
    total_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            with shared.lock:
                shared.status["last_error"] = "capture read failed"
            time.sleep(0.25)
            if not cap.isOpened():
                cap.release()
                cap = _open_capture(source)
            continue

        total_frames += 1
        frames_in_window += 1
        now = time.monotonic()
        elapsed = now - last_window
        fps = frames_in_window / elapsed if elapsed >= 1.0 else None
        if fps is not None:
            last_window = now
            frames_in_window = 0

        cv2.putText(
            frame,
            f"source={source} frames={total_frames}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 255, 20),
            2,
            cv2.LINE_AA,
        )
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            continue

        with shared.lock:
            shared.jpeg = encoded.tobytes()
            shared.status["frames"] = total_frames
            if fps is not None:
                shared.status["fps"] = round(fps, 2)
            shared.status["last_error"] = ""


def make_handler(shared: SharedFrame) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/", "/index.html"}:
                self._send_index()
                return
            if self.path == "/status":
                self._send_status()
                return
            if self.path == "/snapshot.jpg":
                self._send_snapshot()
                return
            if self.path == "/stream.mjpg":
                self._send_stream()
                return
            self.send_error(404)

        def _send_index(self) -> None:
            with shared.lock:
                source = html.escape(str(shared.status.get("source", "")))
            body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Jetson Camera Stream</title>
  <style>
    html, body {{ margin: 0; background: #111; color: #ddd; font-family: system-ui, sans-serif; }}
    header {{ padding: 10px 14px; background: #20242a; display: flex; gap: 16px; align-items: center; }}
    img {{ display: block; width: 100vw; height: calc(100vh - 44px); object-fit: contain; background: #000; }}
    code {{ color: #8ee; }}
  </style>
</head>
<body>
  <header><strong>Jetson Camera</strong><span>source <code>{source}</code></span><span id="status"></span></header>
  <img src="/stream.mjpg" />
  <script>
    async function tick() {{
      const r = await fetch('/status');
      const s = await r.json();
      document.getElementById('status').textContent = `frames ${{s.frames}} | fps ${{s.fps}} | ${{s.last_error || 'ok'}}`;
    }}
    setInterval(tick, 1000); tick();
  </script>
</body>
</html>"""
            payload = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _send_status(self) -> None:
            import json

            with shared.lock:
                payload = json.dumps(shared.status).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _send_snapshot(self) -> None:
            with shared.lock:
                jpeg = shared.jpeg
            if jpeg is None:
                self.send_error(503, "No frame yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.end_headers()
            self.wfile.write(jpeg)

        def _send_stream(self) -> None:
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                with shared.lock:
                    jpeg = shared.jpeg
                if jpeg is None:
                    time.sleep(0.1)
                    continue
                try:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    break

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Tiny MJPEG camera viewer for Jetson bring-up.")
    parser.add_argument("--source", default="0", help="OpenCV camera index or GStreamer pipeline string.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    args = parser.parse_args()

    shared = SharedFrame()
    thread = threading.Thread(
        target=capture_loop,
        args=(shared, args.source, args.width, args.height, args.jpeg_quality),
        daemon=True,
    )
    thread.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(shared))
    stop = False

    def _stop(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True
        server.shutdown()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    print(f"Serving camera source {args.source!r} on http://{args.host}:{args.port}/", flush=True)
    while not stop:
        server.serve_forever(poll_interval=0.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
