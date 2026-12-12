import { createPortal } from "react-dom";
import { useEffect, useLayoutEffect, useState } from "react";
import { sendControl } from "../api";
import { CameraPreview } from "./CameraPreview";
import { record } from "../lib/data";
import { cameraState, Icon, message, type Page, type Status } from "../common";

type Saved = { boxes: boolean; labels: boolean; pose: boolean };
type Layer = keyof Saved | "diagnostics";

export function Video({
  status,
  visible,
  review,
  overlays,
  saved,
  setSaved,
  host,
  setHost,
  notify,
  page,
  requestId,
}: {
  page: Page;
  requestId?: number;
  status: Status;
  visible: boolean;
  review: boolean;
  overlays: boolean;
  saved: Saved;
  setSaved: (state: Saved) => void;
  host: HTMLDivElement | null;
  setHost: (node: HTMLDivElement | null) => void;
  notify: (s: string) => void;
}) {
  const [mobile, setMobile] = useState(matchMedia("(max-width: 899px)").matches);
  const [slot, choose] = useState("A");
  const [collapsed, collapse] = useState(false);
  const [frames, setFrames] = useState<HTMLElement[]>([]);
  useLayoutEffect(() => {
    if (!host || !review || mobile) {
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
  }, [review, mobile, host]);
  function enlarge(id: string) {
    const label = zoom ? "Close enlarged camera" : "Enlarge " + (id === "A" ? "Inside" : "Outside");
    return (
      <button title={label} aria-label={label} className="zoom" onClick={() => setZoom(zoom ? "" : id)}>
        <Icon name={zoom ? "close" : "expand"} />
      </button>
    );
  }
  const [pending, setPending] = useState<{ name: Layer; value: boolean; sent?: boolean }>();
  const [zoom, setZoom] = useState("");
  useEffect(() => {
    const media = matchMedia("(max-width: 899px)");
    const change = () => {
      setMobile(media.matches);
      setZoom("");
    };
    media.addEventListener("change", change);
    return () => media.removeEventListener("change", change);
  }, []);
  useEffect(() => {
    collapse(!["home", "cameras", "recordings"].includes(page));
    setZoom("");
  }, [page]);
  useEffect(() => {
    if (review) collapse(false);
  }, [review, requestId]);
  useEffect(() => {
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setZoom("");
      }
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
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
      </button>
    );
  }
  return (
    <aside
      className="monitor"
      data-slot={slot}
      data-folded={mobile && collapsed}
      data-zoom={zoom}
      aria-label="Camera viewer"
    >
      <div className="feed-tools">
        {review &&
          frames.map((frame) => {
            const id = frame.parentElement?.dataset.cam ?? "A";
            return createPortal(enlarge(id), frame, id);
          })}
        {mobile && (
          <div className="choice">
            {["A", "B"].map((v, i) => (
              <button
                key={v}
                aria-pressed={slot === v && !collapsed}
                onClick={() => {
                  choose(v);
                  collapse(false);
                }}
              >
                {i ? "Outside" : "Inside"}
              </button>
            ))}
          </div>
        )}
        {overlays && (
          <div
            className="choice layers"
            title={review ? "Local playback overlays" : "Changes the live stream for all viewers"}
          >
            {option("boxes", "Boxes")}
            {option("labels", "Names")}
            {option("pose", "Pose")}
            {!review && option("diagnostics", "Diagnostics")}
          </div>
        )}
        {mobile && (
          <button
            aria-label="Show or hide cameras"
            aria-expanded={!collapsed}
            onClick={() => collapse(!collapsed)}
          >
            <Icon name="down" />
          </button>
        )}
      </div>
      {!review && (
        <div className="cams">
          {(["A", "B"] as const).map((id) => {
            const { live, dark, label } = cameraState(status, id);
            const title = id === "A" ? "Inside" : "Outside";
            return (
              <div className="cam-wrap" key={id} data-cam={id}>
                <div className="cam-frame">
                  <CameraPreview
                    slot={id}
                    active={visible && (!mobile || (!collapsed && slot === id))}
                    role={title}
                    showCaption={false}
                  />
                  {!mobile && enlarge(id)}
                  {(!live || dark) && (
                    <span className="feed-notice">
                      {dark && id === "A" ? "Low light · Inside footage skipped" : label}
                    </span>
                  )}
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
