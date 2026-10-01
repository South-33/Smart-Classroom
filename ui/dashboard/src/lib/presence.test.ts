import { describe, expect, it } from "vitest";
import type { SmartCampusStatus } from "../types";
import { liveRoomPresence } from "./presence";

describe("liveRoomPresence", () => {
  it("uses the engine-owned presence snapshot", () => {
    const status = {
      presence: { available: true, total: 3, named: ["Alice", "Alice"], anonymous: 1 },
      streams: {},
    } as SmartCampusStatus;

    expect(liveRoomPresence(status)).toEqual({
      available: true,
      total: 3,
      labels: ["Alice"],
      anonymous: 1,
    });
  });

  it("keeps unavailable distinct from an empty room", () => {
    const status = {
      presence: { available: false, total: 0, named: [], anonymous: 0 },
    } as SmartCampusStatus;

    expect(liveRoomPresence(status).available).toBe(false);
  });

  it("does not rebuild live presence from stream tracks when the shared projection is missing", () => {
    const status = {
      streams: {
        A: {
          camera: { role: "inside_cam" },
          frame_index: 10,
          tracks: [{ is_known: true, label: "Alice" }],
        },
      },
    } as SmartCampusStatus;

    expect(liveRoomPresence(status)).toEqual({
      available: false,
      total: 0,
      labels: [],
      anonymous: 0,
    });
  });
});
