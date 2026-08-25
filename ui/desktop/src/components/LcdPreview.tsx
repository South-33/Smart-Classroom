import { CameraPreview } from "./CameraPreview";
import { number, record, text } from "../lib/data";
import type { SmartCampusStatus } from "../types";

function lcdPresence(status: SmartCampusStatus | null) {
  const passage = record(status?.passage);
  const occupancy = record(passage.occupancy);
  const streams = record(status?.streams);
  const insideStream = Object.values(streams)
    .map((value) => record(value))
    .find((stream) => {
      const camera = record(stream.camera);
      return `${text(camera.role)} ${text(camera.profile_id)}`.toLowerCase().includes("inside");
    });
  const tracks = Array.isArray(insideStream?.tracks) ? insideStream.tracks.map(record) : [];
  const liveLabels = tracks
    .filter((track) => track.is_known === true && text(track.label).trim())
    .map((track) => text(track.label).trim());
  const ledgerLabels = (Array.isArray(occupancy.named) ? occupancy.named : [])
    .map((label) => text(label).trim())
    .filter(Boolean);
  const labels = [...new Set([...ledgerLabels, ...liveLabels])].sort((a, b) => a.localeCompare(b));
  const total = Math.max(number(occupancy.total), tracks.length, labels.length);
  const anonymous = Math.max(number(occupancy.anonymous), total - labels.length);
  return { total, labels, anonymous };
}

export function LcdPreview({
  status,
  roles,
  onClose,
}: {
  status: SmartCampusStatus | null;
  roles: { A: string; B: string };
  onClose: () => void;
}) {
  const presence = lcdPresence(status);
  return (
    <div className="lcd-modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.currentTarget === event.target) onClose(); }}>
      <div className="lcd-modal" role="dialog" aria-modal="true" aria-label="LCD preview">
        <div className="lcd-modal-bar">
          <strong>LCD</strong>
          <button onClick={onClose} aria-label="Close LCD preview">x</button>
        </div>
        <div className="lcd-screen">
          <CameraPreview slot="B" active role={roles.B} showCaption={false} className="lcd-camera" />
          <CameraPreview slot="A" active role={roles.A} showCaption={false} className="lcd-camera" />
          <div className="lcd-attendance">
            <strong>{presence.total} INSIDE</strong>
            <div className="lcd-roster">
              {presence.labels.slice(0, 3).map((label) => <span key={label}>{label}</span>)}
              {!presence.labels.length && <span>{presence.total ? "No identified names" : "Room is empty"}</span>}
            </div>
            {presence.anonymous > 0 && <small>+ {presence.anonymous} unconfirmed</small>}
          </div>
        </div>
      </div>
    </div>
  );
}
