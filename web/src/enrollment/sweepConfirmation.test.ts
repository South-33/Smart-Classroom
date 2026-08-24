import { describe, expect, it } from "vitest";
import { advanceSweepConfirmation, EMPTY_SWEEP_CONFIRMATION } from "./sweepConfirmation";

describe("sweep pose confirmation", () => {
  it("requires three stable, fresh observations of the same pose", () => {
    const first = advanceSweepConfirmation(EMPTY_SWEEP_CONFIRMATION, "left", 1_000, true);
    const second = advanceSweepConfirmation(first.state, "left", 1_080, true);
    const third = advanceSweepConfirmation(second.state, "left", 1_160, true);

    expect(first.confirmed).toBe(false);
    expect(second.confirmed).toBe(false);
    expect(third.confirmed).toBe(true);
  });

  it("resets when the pose changes, motion is unstable, or frames go stale", () => {
    const first = advanceSweepConfirmation(EMPTY_SWEEP_CONFIRMATION, "left", 1_000, true);
    expect(advanceSweepConfirmation(first.state, "right", 1_080, true).state.hits).toBe(1);
    expect(advanceSweepConfirmation(first.state, "left", 1_080, false).state).toEqual(EMPTY_SWEEP_CONFIRMATION);
    expect(advanceSweepConfirmation(first.state, "left", 1_400, true).state.hits).toBe(1);
  });
});
