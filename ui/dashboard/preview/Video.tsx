import { useEffect, useState } from "react";
import { sendControl } from "../src/api";
import { CameraPreview } from "../src/components/CameraPreview";
import { record } from "../src/lib/data";
import { cameraState, Icon, message, reading, type Page, type Status } from "./common";

type Saved = { boxes: boolean; labels: boolean; pose: boolean };
type Layer = keyof Saved | "diagnostics";

export function Video({
  status,
  visible,
  review,
  overlays,
  saved,
  setSaved,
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
  setHost: (node: HTMLDivElement | null) => void;
  notify: (s: string) => void;
}) {
  const [mobile, setMobile] = useState(matchMedia("(max-width: 899px)").matches);
  const [slot, choose] = useState("A");
  const [collapsed, collapse] = useState(false);
  const [extra, expand] = useState(false);
  const [pending, setPending] = useState<Layer>();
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
    expand(false);
  }, [page]);
  useEffect(() => {
    if (review) collapse(false);
  }, [review, requestId]);
  useEffect(() => {
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        expand(false);
        setZoom("");
      }
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  const live = record(status?.health?.preview_overlays);
  const enabled = (name: Layer) => (review ? name !== "diagnostics" && saved[name] : live[name] === true);
  async function toggle(name: Layer) {
    const value = !enabled(name);
    if (review) {
      setSaved({ ...saved, [name]: value });
      return;
    }
    setPending(name);
    try {
      await sendControl("preview.overlay.set", { name, enabled: value });
    } catch (e) {
      notify(message(e));
    } finally {
      setPending(undefined);
    }
  }
  function option(name: Layer, label: string) {
    return (
      <button
        key={name}
        disabled={!review && (!!pending || status?.state !== "running")}
        onClick={() => toggle(name)}
        aria-pressed={enabled(name)}
        aria-busy={name === pending}
      >
        {name === "boxes" ? <Icon name="box" /> : name === "labels" ? <Icon name="names" /> : null}
        {label}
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
        {review && <b>Playback</b>}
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
            <button aria-label="More overlays" aria-expanded={extra} onClick={() => expand(!extra)}>
              <Icon name="sliders" />
            </button>
            {extra && (
              <div className="extras">
                {option("pose", "Pose")}
                {!review && option("diagnostics", "Diagnostics")}
              </div>
            )}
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
            const { live, fps, dark, label } = cameraState(status, id);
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
                  {!mobile && (
                    <button
                      aria-label={zoom ? "Close enlarged camera" : "Enlarge " + title}
                      className="zoom"
                      onClick={() => setZoom(zoom ? "" : id)}
                    >
                      <Icon name={zoom ? "close" : "expand"} />
                    </button>
                  )}
                </div>
                <div className="cam-label">
                  <b>
                    <strong>{id}</strong>
                    {title}
                  </b>
                  <span>
                    {(!live || dark) && <em>{dark && id === "A" ? "Low light · Footage skipped" : label}</em>}
                    {live && page === "cameras" && reading(fps, " FPS")}
                  </span>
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
