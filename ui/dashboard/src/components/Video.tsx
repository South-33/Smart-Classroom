import { createPortal } from "react-dom";
import { useEffect, useLayoutEffect, useState } from "react";
import { sendControl } from "../api";
import { CameraPreview } from "./CameraPreview";
import { record } from "../lib/data";
import { cameraState, Icon, message, type Status } from "../common";

type Saved = { boxes: boolean; labels: boolean; pose: boolean };
type Layer = keyof Saved | "diagnostics";

export function Video({
  zoom,
  setZoom,
  status,
  visible,
  phone,
  returnLive,
  full,
  toggleFull,
  phoneTools,
  review,
  overlays,
  saved,
  setSaved,
  host,
  setHost,
  notify,
}: {
  zoom: string;
  setZoom: (id: string) => void;
  status: Status;
  visible: boolean;
  phone: boolean;
  returnLive: () => void;
  full: boolean;
  toggleFull: () => void;
  phoneTools: HTMLDivElement | null;
  review: boolean;
  overlays: boolean;
  saved: Saved;
  setSaved: (state: Saved) => void;
  host: HTMLDivElement | null;
  setHost: (node: HTMLDivElement | null) => void;
  notify: (s: string) => void;
}) {
  const [frames, setFrames] = useState<HTMLElement[]>([]);
  useLayoutEffect(() => {
    if (!host || !review) {
      setFrames([]);
      return;
    }
    const find = () => {
      const next = Array.from(host.querySelectorAll<HTMLElement>(".cam-frame"));
      setFrames((old) => (old.length === next.length && old.every((node, i) => node === next[i]) ? old : next));
    };
    find();
    const observer = new MutationObserver(find);
    observer.observe(host, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, [review, host]);
  function enlarge(id: string) {
    const title = id === "A" ? "Inside" : "Outside";
    const liveFeed = !review && visible && cameraState(status, id === "A" ? "A" : "B").live;
    const label = zoom ? "Show both cameras" : "Enlarge " + title;
    return (
      <div className="camera-actions">
        <span className="feed-label">{liveFeed && <i />}{title}</span>
        {!full && <button title={label} aria-label={label} className="zoom" onClick={() => setZoom(zoom ? "" : id)}>
          <Icon name={zoom ? "split" : "maximize"} size={20} />
        </button>}
      </div>
    );
  }
  const [pending, setPending] = useState<{ name: Layer; value: boolean; sent?: boolean }>();
  useEffect(() => {
    const escape = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented || document.querySelector("dialog[open], .more-list")) return;
      if (full) toggleFull();
      else if (zoom) setZoom("");
      else if (phone && review) returnLive();
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [full, toggleFull, zoom, phone, review, returnLive, setZoom]);
  const live = record(status?.health?.preview_overlays);
  const enabled = (name: Layer) => (review ? name !== "diagnostics" && saved[name] : live[name] === true);
  const confirmed = pending && live[pending.name] === pending.value;
  useEffect(() => {
    if (!pending?.sent) return;
    if (confirmed) return setPending(undefined);
    const timer = window.setTimeout(() => {
      setPending(undefined);
      notify("Live overlay change could not be verified.");
    }, 4000);
    return () => clearTimeout(timer);
  }, [pending, confirmed, notify]);
  async function toggle(name: Layer) {
    const value = !enabled(name);
    if (review) {
      setSaved({ ...saved, [name]: value });
      return;
    }
    setPending({ name, value });
    try {
      await sendControl("preview.overlay.set", { name, enabled: value });
      setPending({ name, value, sent: true });
    } catch (e) {
      notify(message(e));
      setPending(undefined);
    }
  }
  function option(name: Layer, label: string) {
    return (
      <button
        key={name}
        aria-label={label}
        title={label + (review ? " · Playback" : " · Live feed")}
        disabled={!review && (!!pending || status?.state !== "running")}
        onClick={() => toggle(name)}
        aria-pressed={enabled(name)}
        aria-busy={!review && name === pending?.name}
        data-intent={!review && name === pending?.name ? pending.value : undefined}
      >
        <Icon name={name === "boxes" ? "box" : name === "labels" ? "names" : name} size={18} />
        {phone && label}
      </button>
    );
  }
  const layers = overlays && (
    <div className="choice layers" title={review ? "Local playback overlays" : "Changes the live stream for all viewers"}>
      {phone && <span>{review ? "Playback" : "Live overlays"}<small>{review ? "Only you" : "All viewers"}</small></span>}
      {option("boxes", "Boxes")}
      {option("labels", "Names")}
      {option("pose", "Pose")}
      {!review && option("diagnostics", "Diagnostics")}
    </div>
  );
  return (
    <aside className="monitor" data-zoom={zoom} data-full={full} aria-label="Camera viewer">
      {zoom && (
        <button className="fullscreen" title={full ? "Exit fullscreen" : "Enter fullscreen"}
          aria-label={full ? "Exit fullscreen" : "Enter fullscreen"} onClick={toggleFull}>
          <Icon name={full ? "shrink" : "expand"} size={20} />
        </button>
      )}
      {zoom && !full && review && !frames.length && (
        <button className="zoom empty-split" aria-label="Show both cameras" onClick={() => setZoom("")}>
          <Icon name="split" size={20} />
        </button>
      )}
      {review && frames.map((frame) => {
        const id = frame.parentElement?.dataset.cam ?? "A";
        return createPortal(enlarge(id), frame, id);
      })}
      {phone && phoneTools ? createPortal(layers, phoneTools) : (
        layers && <div className="feed-tools">{layers}</div>
      )}
      {!review && (
        <div className="cams">
          {(["A", "B"] as const).map((id) => {
            const { live, dark, label } = cameraState(status, id);
            const title = id === "A" ? "Inside" : "Outside";
            // The outside camera can compensate for darkness without losing footage.
            const skipped = dark && id === "A";
            const asleep = visible && skipped && zoom !== id;
            const warn = status && (!live || skipped || (!phone && dark));
            return (
              <div className="cam-wrap" key={id} data-cam={id}>
                <div className="cam-frame">
                  {asleep ? (
                    <button className="sleeping-feed" aria-label="View inside live. Too dark to record" onClick={() => setZoom(id)}>
                      <span className="sleeping-title">Inside</span>
                      <span className="feed-notice">Too dark to record</span>
                      <span className="watch-live"><Icon name="play" size={14} />View live</span>
                    </button>
                  ) : <>
                    <CameraPreview
                      slot={id}
                      active={visible}
                      role={title}
                      showCaption={false}
                      retryLabel="Preview unavailable. Retrying…"
                    />
                    {enlarge(id)}
                    {warn && (
                      <span className="feed-notice">
                        {skipped
                          ? phone ? "Too dark to record" : "Low light · Inside footage skipped"
                          : label}
                      </span>
                    )}
                  </>}
                </div>
              </div>
            );
          })}
        </div>
      )}
      <div className="player" ref={setHost} />
    </aside>
  );
}
