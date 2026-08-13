import { describe, expect, it } from "vitest";
import { canReuseHostedEnrollmentSession } from "./sessionPolicy";
import {
  classifyEnrollmentError,
  isCapabilityUsable,
  isEnrollmentTerminal,
  isEnrollmentWaitingForWorker,
  userFacingEnrollmentError,
} from "./domain";

describe("enrollment domain", () => {
  it("recognizes terminal and worker-waiting states", () => {
    expect(isEnrollmentTerminal("completed")).toBe(true);
    expect(isEnrollmentTerminal("processing")).toBe(false);
    expect(isEnrollmentWaitingForWorker("uploaded")).toBe(true);
    expect(isEnrollmentWaitingForWorker("failed")).toBe(false);
  });

  it("requires useful lifetime for a capability", () => {
    expect(isCapabilityUsable(15_000, 10_000)).toBe(false);
    expect(isCapabilityUsable(15_006, 10_000)).toBe(true);
    expect(isCapabilityUsable(Number.NaN, 10_000)).toBe(false);
  });

  it("classifies retryable and trust-boundary failures", () => {
    expect(classifyEnrollmentError("Invalid or expired pilot access grant")).toBe("access");
    expect(classifyEnrollmentError("Upload failed for photo 2")).toBe("network");
    expect(classifyEnrollmentError("Enrollment processing failed")).toBe("processing");
    expect(userFacingEnrollmentError("Upload failed for photo 2", "fallback")).toContain("connection");
    expect(userFacingEnrollmentError("unexpected", "fallback")).toBe("fallback");
  });

  it("does not reuse a session when an immutable request changes", () => {
    const existing = {
      sessionTokenHash: "hash",
      sessionTokenExpiresAt: 100_000,
      studentId: "student-1",
      targetCount: 7,
      noticeVersion: "school-pilot-v1",
    };
    expect(canReuseHostedEnrollmentSession(existing, {
      sessionTokenHash: "hash",
      studentId: "student-1",
      targetCount: 7,
      noticeVersion: "school-pilot-v1",
    })).toBe(true);
    expect(canReuseHostedEnrollmentSession(existing, {
      sessionTokenHash: "hash",
      studentId: "student-1",
      targetCount: 8,
      noticeVersion: "school-pilot-v1",
    })).toBe(false);
  });
});
