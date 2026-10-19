import { useEffect, useRef, useState } from "react";
import { streamPreview } from "../api";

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
  resetKey?: string | number;
}) {
  const [hasLiveFrame, setHasLiveFrame] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const liveUrl = useRef<string | null>(null);
  const image = useRef<HTMLImageElement | null>(null);
  const supplied = suppliedSrc !== undefined;

  useEffect(() => {
    const clearFrame = () => {
      if (liveUrl.current) URL.revokeObjectURL(liveUrl.current);
      liveUrl.current = null;
      if (image.current && !supplied) image.current.removeAttribute("src");
      setHasLiveFrame(false);
      setError(null);
      setUnavailable(false);
    };
    clearFrame();
    if (supplied || !active) return clearFrame;

    const controller = new AbortController();
    let cancelled = false;
    const delay = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

    async function run() {
      while (!cancelled) {
        try {
          await streamPreview(slot, controller.signal, (packet) => {
            if (cancelled || !image.current) return;
            const nextUrl = URL.createObjectURL(new Blob([packet.jpeg.buffer], { type: "image/jpeg" }));
            const previousUrl = liveUrl.current;
            liveUrl.current = nextUrl;
            image.current.src = nextUrl;
            if (previousUrl) URL.revokeObjectURL(previousUrl);
            setHasLiveFrame(true);
            setUnavailable(false);
            setError(null);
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

  return (
    <figure className={`camera-preview ${className}`.trim()}>
      <div className="camera-image-wrap">
        <img
          ref={image}
          src={displaySrc ?? undefined}
          alt={slot === "TERMINAL" ? "Jetson screen" : `Camera ${slot} preview`}
          hidden={!hasFrame}
          decoding="async"
        />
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
      {!supplied && error && <div className="camera-error">{error}</div>}
    </figure>
  );
}
