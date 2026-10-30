import { describe, expect, it } from "vitest";
import { canReuseHostedEnrollmentSession } from "@smartcampus/backend/sessionPolicy";
import {
  classifyEnrollmentError,
  isEnrollmentTerminal,
  isEnrollmentWaitingForWorker,
  userFacingEnrollmentError,
  userFacingEnrollmentRejection,
} from "./domain";

describe("enrollment domain", () => {
  it("recognizes terminal and worker-waiting states", () => {
    expect(isEnrollmentTerminal("completed")).toBe(true);
    expect(isEnrollmentTerminal("processing")).toBe(false);
    expect(isEnrollmentWaitingForWorker("uploaded")).toBe(true);
    expect(isEnrollmentWaitingForWorker("failed")).toBe(false);
  });

  it("classifies retryable and trust-boundary failures", () => {
    expect(classifyEnrollmentError("Invalid or expired enrollment session capability")).toBe("access");
    expect(classifyEnrollmentError("Upload failed for photo 2")).toBe("network");
    expect(classifyEnrollmentError("Enrollment processing failed")).toBe("processing");
    expect(userFacingEnrollmentError("Upload failed for photo 2", "fallback")).toContain("connection");
    expect(userFacingEnrollmentError("unexpected", "fallback")).toBe("fallback");
  });

  it("explains final pose rejection without suggesting the same upload again", () => {
    expect(userFacingEnrollmentRejection("Turn slightly more left for left_34 prompt"))
      .toContain("Turn slightly more left");
    expect(userFacingEnrollmentRejection()).toContain("repeat the face scan");
  });

  it("does not reuse a session when an immutable request changes", () => {
    const existing = {
      sessionTokenHash: "hash",
      sessionTokenExpiresAt: 100_000,
      studentId: "student-1",
      targetCount: 7,
    };
    expect(canReuseHostedEnrollmentSession(existing, {
      sessionTokenHash: "hash",
      studentId: "student-1",
      targetCount: 7,
    })).toBe(true);
    expect(canReuseHostedEnrollmentSession(existing, {
      sessionTokenHash: "hash",
      studentId: "student-1",
      targetCount: 8,
    })).toBe(false);
  });
});
