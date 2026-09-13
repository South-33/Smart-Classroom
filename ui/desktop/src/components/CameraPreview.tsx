import { useEffect, useRef, useState } from "react";
import { previewFrame } from "../api";
import { acceptsPreviewPacket, previewCursor, type PreviewCursor } from "../lib/preview";

export function CameraPreview({
  slot,
  active,
  role,
  showCaption = true,
  className = "",
  src: suppliedSrc,
  statusLabel,
  emptyLabel,
  resetKey,
}: {
  slot: "A" | "B";
  active: boolean;
  role?: string;
  showCaption?: boolean;
  className?: string;
  src?: string | null;
  statusLabel?: string;
  emptyLabel?: string;
  resetKey?: string | number;
}) {
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [sourceAgeMs, setSourceAgeMs] = useState<number | null>(null);
  const cursor = useRef<PreviewCursor>({});
  const supplied = suppliedSrc !== undefined;

  useEffect(() => {
    const reset = () => {
      cursor.current = {};
      setSrc(null);
      setError(null);
      setUnavailable(false);
      setSourceAgeMs(null);
    };
    if (supplied) {
      reset();
      return;
    }
    if (!active) {
      reset();
      return;
    }
    reset();
    let cancelled = false;
    async function loop() {
      while (!cancelled) {
        try {
          const packet = await previewFrame(slot, cursor.current.sequence, cursor.current.generation);
          if (cancelled) return;
          if (packet) {
            if (!acceptsPreviewPacket(cursor.current, packet)) continue;
            cursor.current = previewCursor(packet);
            setSrc(packet.dataUrl);
            setUnavailable(false);
            setSourceAgeMs(packet.sourceAgeMs);
            setError(null);
          } else {
            setUnavailable(true);
            setSourceAgeMs(null);
            await new Promise((resolve) => setTimeout(resolve, 150));
          }
        } catch (reason) {
          if (cancelled) return;
          setUnavailable(true);
          setSourceAgeMs(null);
          setError(reason instanceof Error ? reason.message : String(reason));
          await new Promise((resolve) => setTimeout(resolve, 700));
        }
      }
    }
    void loop();
    return () => {
      cancelled = true;
    };
  }, [active, slot, supplied, resetKey]);

  const displaySrc = supplied ? suppliedSrc : src;
  const liveRole = role || (slot === "A" ? "Inside" : "Outside");
  const displayStatus = statusLabel ?? (
    active
      ? unavailable
        ? src ? "Last frame · reconnecting" : "Preview unavailable"
        : sourceAgeMs === null
          ? liveRole
          : `${liveRole} · ${Math.round(sourceAgeMs)} ms old`
      : "Paused"
  );
  const displayEmpty = emptyLabel ?? (
    active ? (unavailable ? "Preview unavailable" : "Waiting for frame...") : "Preview paused"
  );

  return (
    <figure className={`camera-preview ${className}`.trim()}>
      <div className="camera-image-wrap">
        {displaySrc ? <img src={displaySrc} alt={`Camera ${slot} preview`} /> : <div className="camera-empty">{displayEmpty}</div>}
        {!supplied && displaySrc && unavailable && <div className="camera-stale" role="status">Reconnecting · showing last frame</div>}
      </div>
      {showCaption && (
        <figcaption>
          <span>Camera {slot}</span>
          <span>{displayStatus}</span>
        </figcaption>
      )}
      {!supplied && error && <div className="camera-error">{error}</div>}
    </figure>
  );
}
