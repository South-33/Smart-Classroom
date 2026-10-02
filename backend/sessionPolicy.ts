export type EnrollmentReuseCandidate = {
  sessionTokenHash?: string;
  sessionTokenExpiresAt?: number;
  studentId: string;
  targetCount: number;
};

export type EnrollmentReuseRequest = {
  sessionTokenHash: string;
  studentId: string;
  targetCount: number;
};

export function canReuseHostedEnrollmentSession(
  existing: EnrollmentReuseCandidate,
  requested: EnrollmentReuseRequest,
): boolean {
  return existing.sessionTokenHash === requested.sessionTokenHash
    && typeof existing.sessionTokenExpiresAt === "number"
    && existing.studentId === requested.studentId
    && existing.targetCount === requested.targetCount;
}
