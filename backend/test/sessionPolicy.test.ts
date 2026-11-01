import assert from "node:assert/strict";
import { test } from "node:test";
import { canReuseHostedEnrollmentSession } from "../sessionPolicy.ts";

test("hosted enrollment reuses only the same immutable session inputs", () => {
  const existing = {
    sessionTokenHash: "hash",
    sessionTokenExpiresAt: 100_000,
    studentId: "student-1",
    targetCount: 3,
  };
  assert.equal(canReuseHostedEnrollmentSession(existing, {
    sessionTokenHash: "hash", studentId: "student-1", targetCount: 3,
  }), true);
  assert.equal(canReuseHostedEnrollmentSession(existing, {
    sessionTokenHash: "hash", studentId: "student-1", targetCount: 7,
  }), false);
});
