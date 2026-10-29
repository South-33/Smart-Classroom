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
  const liveUrls = useRef<[string | null, string | null]>([null, null]);
  const liveImages = useRef<[HTMLImageElement | null, HTMLImageElement | null]>([null, null]);
  const liveVideo = useRef<HTMLVideoElement | null>(null);
  const visibleBuffer = useRef<0 | 1>(0);
  const pendingBuffer = useRef<0 | 1 | null>(null);
  const loadGeneration = useRef(0);
  const supplied = suppliedSrc !== undefined;

  useEffect(() => {
    const clearFrame = () => {
      loadGeneration.current += 1;
      for (const index of [0, 1] as const) {
        const node = liveImages.current[index];
        if (node && !supplied) {
          node.onload = null;
          node.onerror = null;
          node.removeAttribute("src");
          node.hidden = true;
        }
        const url = liveUrls.current[index];
        if (url) URL.revokeObjectURL(url);
        liveUrls.current[index] = null;
      }
      visibleBuffer.current = 0;
      pendingBuffer.current = null;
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
            // The video owner releases its MediaSource on failure. No old
            // decoded image remains available to display as a last frame.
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
            if (pendingBuffer.current !== null) return;
            const nextBuffer = (visibleBuffer.current === 0 ? 1 : 0) as 0 | 1;
            const nextImage = liveImages.current[nextBuffer];
            if (!nextImage) return;
            const nextUrl = URL.createObjectURL(new Blob([packet.jpeg.buffer], { type: "image/jpeg" }));
            const pendingUrl = liveUrls.current[nextBuffer];
            const generation = ++loadGeneration.current;
            if (pendingUrl) URL.revokeObjectURL(pendingUrl);
            liveUrls.current[nextBuffer] = nextUrl;
            pendingBuffer.current = nextBuffer;

            nextImage.onload = () => {
              if (cancelled || generation !== loadGeneration.current) return;
              pendingBuffer.current = null;
              const previousBuffer = visibleBuffer.current;
              const previousImage = liveImages.current[previousBuffer];
              nextImage.hidden = false;
              if (previousImage && previousImage !== nextImage) previousImage.hidden = true;
              visibleBuffer.current = nextBuffer;
              const previousUrl = liveUrls.current[previousBuffer];
              if (previousUrl) {
                URL.revokeObjectURL(previousUrl);
                liveUrls.current[previousBuffer] = null;
                if (previousImage) previousImage.removeAttribute("src");
              }
              setHasLiveFrame(true);
              setUnavailable(false);
              setError(null);
            };
            nextImage.onerror = () => {
              if (generation !== loadGeneration.current) return;
              pendingBuffer.current = null;
              URL.revokeObjectURL(nextUrl);
              liveUrls.current[nextBuffer] = null;
              nextImage.removeAttribute("src");
              setUnavailable(true);
              setError("Preview frame could not be decoded");
            };
            nextImage.src = nextUrl;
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
          <>
            <img ref={(node) => { liveImages.current[0] = node; }} alt="" aria-hidden="true" hidden decoding="async" />
            <img ref={(node) => { liveImages.current[1] = node; }} alt="" aria-hidden="true" hidden decoding="async" />
          </>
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
      {!supplied && error && <div className="camera-error">{error}</div>}
    </figure>
  );
}
