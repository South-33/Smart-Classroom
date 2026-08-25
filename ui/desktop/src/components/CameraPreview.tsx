import { useEffect, useRef, useState } from "react";
import { previewFrame } from "../api";

export function CameraPreview({
  slot,
  active,
  role,
  showCaption = true,
  className = "",
}: {
  slot: "A" | "B";
  active: boolean;
  role?: string;
  showCaption?: boolean;
  className?: string;
}) {
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const sequence = useRef<number | undefined>(undefined);

  useEffect(() => {
    if (!active) {
      sequence.current = undefined;
      setError(null);
      return;
    }
    let cancelled = false;
    async function loop() {
      while (!cancelled) {
        try {
          const packet = await previewFrame(slot, sequence.current);
          if (cancelled) return;
          if (packet) {
            sequence.current = packet.sequence;
            setSrc(packet.dataUrl);
            setError(null);
          }
        } catch (reason) {
          if (cancelled) return;
          setError(reason instanceof Error ? reason.message : String(reason));
          await new Promise((resolve) => setTimeout(resolve, 700));
        }
      }
    }
    void loop();
    return () => {
      cancelled = true;
    };
  }, [active, slot]);

  return (
    <figure className={`camera-preview ${className}`.trim()}>
      <div className="camera-image-wrap">
        {src ? <img src={src} alt={`Camera ${slot} preview`} /> : <div className="camera-empty">{active ? "Waiting for frame..." : "Preview paused"}</div>}
      </div>
      {showCaption && (
        <figcaption>
          <span>Camera {slot}</span>
          <span>{active ? (role || (slot === "A" ? "Inside" : "Outside")) : "Paused"}</span>
        </figcaption>
      )}
      {error && <div className="camera-error">{error}</div>}
    </figure>
  );
}
