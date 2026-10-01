import type { SmartCampusStatus } from "../types";
import { number, record, text } from "./data";

export interface LiveRoomPresence {
  available: boolean;
  total: number;
  labels: string[];
  anonymous: number;
}

export function liveRoomPresence(status: SmartCampusStatus | null): LiveRoomPresence {
  const presence = record(status?.presence);
  if (Object.keys(presence).length) {
    const labels = Array.isArray(presence.named)
      ? [...new Set(presence.named.map((label) => text(label).trim()).filter(Boolean))].sort((a, b) => a.localeCompare(b))
      : [];
    return {
      available: presence.available === true,
      total: Math.max(0, number(presence.total)),
      labels,
      anonymous: Math.max(0, number(presence.anonymous)),
    };
  }
  return { available: false, total: 0, labels: [], anonymous: 0 };
}
