import { describe, expect, it } from "vitest";
import { canReuseHostedEnrollmentSession } from "@smartcampus/backend/sessionPolicy";

describe("enrollment session recovery", () => {
  it("does not reuse a session with different immutable inputs", () => {
    const existing = {
      sessionTokenHash: "hash",
      sessionTokenExpiresAt: 100_000,
      studentId: "student-1",
      targetCount: 3,
    };
    expect(canReuseHostedEnrollmentSession(existing, {
      sessionTokenHash: "hash", studentId: "student-1", targetCount: 3,
    })).toBe(true);
    expect(canReuseHostedEnrollmentSession(existing, {
      sessionTokenHash: "hash", studentId: "student-1", targetCount: 7,
    })).toBe(false);
  });
});
