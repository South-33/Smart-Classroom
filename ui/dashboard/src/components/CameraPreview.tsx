import { useEffect, useRef, useState } from "react";
import { streamPreview } from "../api";
import { playLiveCameraVideo } from "../lib/liveVideo";

export function CameraPreview({
  slot,
  active,
  role,
  showCaption = true,
  className = "",
  src: suppliedSrc,
  statusLabel,
  notice,
  emptyLabel,
  retryLabel,
  resetKey,
}: {
  slot: "A" | "B" | "TERMINAL";
  active: boolean;
  role?: string;
  showCaption?: boolean;
  className?: string;
  src?: string | null;
  statusLabel?: string;
  notice?: string;
  emptyLabel?: string;
  retryLabel?: string;
  resetKey?: string | number;
}) {
  const [hasLiveFrame, setHasLiveFrame] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const liveVideo = useRef<HTMLVideoElement | null>(null);
  const terminalCanvas = useRef<HTMLCanvasElement | null>(null);
  const terminalDecodePending = useRef(false);
  const loadGeneration = useRef(0);
  const supplied = suppliedSrc !== undefined;

  useEffect(() => {
    const clearFrame = () => {
      loadGeneration.current += 1;
      terminalDecodePending.current = false;
      const canvas = terminalCanvas.current;
      if (canvas) {
        const context = canvas.getContext("2d");
        context?.clearRect(0, 0, canvas.width, canvas.height);
      }
      setHasLiveFrame(false);
      setError(null);
      setUnavailable(false);
    };
    clearFrame();
    if (supplied || !active) return clearFrame;

    const controller = new AbortController();
    let cancelled = false;
    const delay = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

    if (slot !== "TERMINAL") {
      const cameraSlot: "A" | "B" = slot;
      const video = liveVideo.current;
      if (!video) return clearFrame;
      async function runVideo() {
        while (!cancelled) {
          try {
            await playLiveCameraVideo(cameraSlot, video!, controller.signal, () => {
              if (cancelled) return;
              setHasLiveFrame(true);
              setUnavailable(false);
              setError(null);
            });
          } catch (reason) {
            if (cancelled || controller.signal.aborted) return;
            // Releasing the MediaSource also discards its last frame.
            setHasLiveFrame(false);
            setUnavailable(true);
            setError(reason instanceof Error ? reason.message : String(reason));
            await delay(700);
          }
        }
      }
      void runVideo();
      return () => {
        cancelled = true;
        controller.abort();
        clearFrame();
      };
    }

    async function run() {
      while (!cancelled) {
        try {
          await streamPreview("TERMINAL", controller.signal, (packet) => {
            if (cancelled) return;
            if (terminalDecodePending.current) return;
            terminalDecodePending.current = true;
            const generation = ++loadGeneration.current;
            const blob = new Blob([packet.jpeg], { type: "image/jpeg" });
            void createImageBitmap(blob).then((bitmap) => {
              try {
                if (cancelled || generation !== loadGeneration.current) return;
                const canvas = terminalCanvas.current;
                if (!canvas) return;
                if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
                  canvas.width = bitmap.width;
                  canvas.height = bitmap.height;
                }
                const context = canvas.getContext("2d");
                if (!context) {
                  setUnavailable(true);
                  setError("Preview canvas is unavailable");
                  return;
                }
                context.drawImage(bitmap, 0, 0);
                setHasLiveFrame(true);
                setUnavailable(false);
                setError(null);
              } finally {
                bitmap.close();
                if (generation === loadGeneration.current) {
                  terminalDecodePending.current = false;
                }
              }
            }).catch(() => {
              if (cancelled || generation !== loadGeneration.current) return;
              terminalDecodePending.current = false;
              setUnavailable(true);
              setError("Preview frame could not be decoded");
            });
          });
        } catch (reason) {
          if (cancelled || controller.signal.aborted) return;
          setUnavailable(true);
          setError(reason instanceof Error ? reason.message : String(reason));
          await delay(700);
        }
      }
    }
    void run();
    return () => {
      cancelled = true;
      controller.abort();
      clearFrame();
    };
  }, [active, slot, supplied, resetKey]);

  const displaySrc = supplied ? suppliedSrc : null;
  const hasFrame = supplied ? Boolean(displaySrc) : hasLiveFrame;
  const liveRole = role || (slot === "A" ? "Inside" : "Outside");
  const displayStatus = statusLabel ?? (
    active
      ? unavailable
        ? hasFrame ? "Last frame - reconnecting" : "Preview unavailable"
        : liveRole
      : "Paused"
  );
  const displayEmpty = emptyLabel ?? (
    active ? (unavailable ? "Preview unavailable" : "Waiting for frame...") : "Preview paused"
  );
  const imageLabel = slot === "TERMINAL" ? "Jetson screen" : "Camera " + slot + " preview";

  return (
    <figure className={`camera-preview ${className}`.trim()}>
      <div className="camera-image-wrap" role={!supplied ? "img" : undefined} aria-label={!supplied ? imageLabel : undefined}>
        {supplied ? (
          <img src={displaySrc ?? undefined} alt={imageLabel} hidden={!hasFrame} decoding="async" />
        ) : slot !== "TERMINAL" ? (
          <video
            ref={liveVideo}
            aria-label={imageLabel}
            hidden={!hasFrame}
            muted
            autoPlay
            playsInline
          />
        ) : (
          <canvas ref={terminalCanvas} aria-hidden="true" hidden={!hasFrame} />
        )}
        {!hasFrame && <div className="camera-empty">{displayEmpty}</div>}
        {!supplied && hasFrame && unavailable && <div className="camera-stale" role="status">Reconnecting - showing last frame</div>}
        {!unavailable && notice && <div className="camera-notice" role="status">{notice}</div>}
      </div>
      {showCaption && (
        <figcaption>
          <span>{slot === "TERMINAL" ? "LCD" : `Camera ${slot}`}</span>
          <span>{displayStatus}</span>
        </figcaption>
      )}
      {!supplied && error && (
        <div className="camera-error" title={retryLabel ? error : undefined}>{retryLabel ?? error}</div>
      )}
    </figure>
  );
}
