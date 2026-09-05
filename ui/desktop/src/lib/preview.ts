import type { PreviewPacket } from "../api";

export interface PreviewCursor {
  generation?: string;
  sequence?: number;
}

export function acceptsPreviewPacket(cursor: PreviewCursor, packet: PreviewPacket): boolean {
  if (!packet.generation || !Number.isSafeInteger(packet.sequence) || packet.sequence <= 0) return false;
  if (!Number.isFinite(packet.sourceAgeMs) || packet.sourceAgeMs < 0) return false;
  if (!Number.isFinite(packet.requestMs) || packet.requestMs < 0) return false;
  if (!/^\d+$/.test(packet.capturedAtNs) || !/^\d+$/.test(packet.publishedAtNs)) return false;
  if (!cursor.generation || cursor.sequence === undefined) return true;
  if (packet.generation !== cursor.generation) return true;
  return packet.sequence > cursor.sequence;
}

export function previewCursor(packet: PreviewPacket): PreviewCursor {
  return { generation: packet.generation, sequence: packet.sequence };
}
