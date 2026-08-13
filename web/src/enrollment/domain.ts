export const ENROLLMENT_STATUSES = [
  "created",
  "uploading",
  "uploaded",
  "processing",
  "completed",
  "failed",
  "canceled",
] as const;

export type EnrollmentStatus = typeof ENROLLMENT_STATUSES[number];

export function isEnrollmentTerminal(status: string): status is "completed" | "failed" | "canceled" {
  return status === "completed" || status === "failed" || status === "canceled";
}

export function isEnrollmentWaitingForWorker(status: string): boolean {
  return status === "created" || status === "uploading" || status === "uploaded" || status === "processing";
}

export function isCapabilityUsable(expiresAt: number, now = Date.now(), minimumLifetimeMs = 5_000): boolean {
  return Number.isFinite(expiresAt) && expiresAt - now > minimumLifetimeMs;
}

export type EnrollmentErrorKind = "access" | "network" | "processing" | "unknown";

export function classifyEnrollmentError(message: string): EnrollmentErrorKind {
  const normalized = message.toLowerCase();
  if (normalized.includes("pilot access") || normalized.includes("capability") || normalized.includes("unauthorized")) {
    return "access";
  }
  if (
    normalized.includes("network")
    || normalized.includes("timed out")
    || normalized.includes("failed to fetch")
    || normalized.includes("upload failed")
  ) {
    return "network";
  }
  if (normalized.includes("processing") || normalized.includes("enrollment")) return "processing";
  return "unknown";
}

export function userFacingEnrollmentError(message: string, fallback: string): string {
  switch (classifyEnrollmentError(message)) {
    case "access":
      return "Pilot access is no longer valid. Start again with a current school pilot code.";
    case "network":
      return "The connection was interrupted. Your captured poses are still available to retry.";
    case "processing":
      return "The enrollment could not be completed. Please retry saving or ask the pilot contact for help.";
    default:
      return fallback;
  }
}
