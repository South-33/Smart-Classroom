import { v } from "convex/values";
import { internalQuery, mutation, query, type QueryCtx } from "./_generated/server";
import type { Id } from "./_generated/dataModel";
import { canReuseHostedEnrollmentSession } from "../src/enrollment/sessionPolicy";

const PROCESSING_CLAIM_TIMEOUT_MS = 10 * 60 * 1000;
const PILOT_ACCESS_GRANT_TTL_MS = 15 * 60 * 1000;
const SESSION_TOKEN_TTL_MS = 2 * 60 * 60 * 1000;
const DEFAULT_TARGET_COUNT = 7;
const MAX_TARGET_COUNT = 64;
const MAX_LABEL_LENGTH = 128;
const MAX_METADATA_LENGTH = 256;
const MAX_NOTICE_VERSION_LENGTH = 64;
const MAX_AUTHORIZATION_REFERENCE_LENGTH = 128;
const MAX_ENROLLMENT_FRAME_BYTES = 16 * 1024 * 1024;
const MAX_PROCESSING_FRAME_BYTES = 2 * 1024 * 1024;

type SessionCapability = {
  sessionToken: string;
  expiresAt: number;
};

function randomCapability(): string {
  return `${crypto.randomUUID()}${crypto.randomUUID()}`;
}

async function hashCapability(value: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function requireNoticeVersion(value: string): string {
  const noticeVersion = value.trim();
  if (!noticeVersion || noticeVersion.length > MAX_NOTICE_VERSION_LENGTH) {
    throw new Error(`Notice version must be 1-${MAX_NOTICE_VERSION_LENGTH} characters`);
  }
  return noticeVersion;
}

function optionalAuthorizationReference(value: string | undefined): string | undefined {
  const reference = value?.trim();
  if (reference && reference.length > MAX_AUTHORIZATION_REFERENCE_LENGTH) {
    throw new Error(`Authorization reference must be at most ${MAX_AUTHORIZATION_REFERENCE_LENGTH} characters`);
  }
  return reference || undefined;
}

function requirePilotAccessCode(accessCode: string): void {
  const expectedCode = process.env.PILOT_ACCESS_CODE?.trim();
  if (!expectedCode || accessCode.trim() !== expectedCode) {
    throw new Error("Invalid or unavailable pilot access code");
  }
}

type ReadCtx = Pick<QueryCtx, "db">;

async function readGrant(ctx: ReadCtx, token: string) {
  const tokenHash = await hashCapability(token);
  return await ctx.db
    .query("pilotAccessGrants")
    .withIndex("by_token_hash", (q: any) => q.eq("tokenHash", tokenHash))
    .unique();
}

async function requireSessionCapability(ctx: ReadCtx, sessionId: Id<"enrollmentSessions">, sessionToken: string) {
  const session = await ctx.db.get("enrollmentSessions", sessionId);
  if (!session) throw new Error("Enrollment session not found");
  const tokenHash = await hashCapability(sessionToken);
  if (
    !session.sessionTokenHash
    || typeof session.sessionTokenExpiresAt !== "number"
    || tokenHash !== session.sessionTokenHash
    || session.sessionTokenExpiresAt <= Date.now()
  ) {
    throw new Error("Invalid or expired enrollment session capability");
  }
  return session;
}

function requireWorkerToken(token: string | undefined) {
  const expectedToken = process.env.MODEL_WORKER_TOKEN;
  if (!expectedToken || token !== expectedToken) throw new Error("Invalid worker token");
}

function optionalMetadata(value: string | undefined, field: string): string | undefined {
  const trimmed = value?.trim();
  if (trimmed && trimmed.length > MAX_METADATA_LENGTH) {
    throw new Error(`${field} is too long`);
  }
  return trimmed || undefined;
}

export const createSession = mutation({
  args: {
    studentId: v.string(),
    pilotAccessToken: v.string(),
    sessionToken: v.string(),
    noticeVersion: v.string(),
    noticeAcknowledgedAt: v.number(),
    authorizationReference: v.optional(v.string()),
    sourceName: v.optional(v.string()),
    deviceLabel: v.optional(v.string()),
    targetCount: v.optional(v.number()),
  },
  handler: async (ctx, args) => {
    const studentId = args.studentId.trim();
    if (!studentId || studentId.length > MAX_LABEL_LENGTH) {
      throw new Error(`Student ID must be 1-${MAX_LABEL_LENGTH} characters`);
    }
    const targetCount = args.targetCount ?? DEFAULT_TARGET_COUNT;
    if (!Number.isInteger(targetCount) || targetCount < 1 || targetCount > MAX_TARGET_COUNT) {
      throw new Error(`Target count must be an integer between 1 and ${MAX_TARGET_COUNT}`);
    }
    if (args.sessionToken.trim().length < 32) throw new Error("Invalid enrollment session capability");
    const noticeVersion = requireNoticeVersion(args.noticeVersion);
    const now = Date.now();
    if (!Number.isFinite(args.noticeAcknowledgedAt)
      || args.noticeAcknowledgedAt > now + 60_000
      || args.noticeAcknowledgedAt < now - 15 * 60_000) {
      throw new Error("Enrollment notice acknowledgement is invalid or expired");
    }
    const grant = await readGrant(ctx, args.pilotAccessToken);
    if (!grant || grant.expiresAt <= now) throw new Error("Invalid or expired pilot access grant");
    const sessionTokenHash = await hashCapability(args.sessionToken);
    if (grant.sessionId) {
      const existing = await ctx.db.get("enrollmentSessions", grant.sessionId);
      if (!existing) throw new Error("Pilot access grant has already been used");
      if (typeof existing.sessionTokenExpiresAt === "number" && canReuseHostedEnrollmentSession(existing, {
        sessionTokenHash,
        studentId,
        targetCount,
        noticeVersion,
      })) {
        return {
          sessionId: existing._id,
          sessionToken: args.sessionToken,
          expiresAt: existing.sessionTokenExpiresAt,
        } satisfies SessionCapability & { sessionId: typeof existing._id };
      }
      if (existing.status !== "failed" && existing.status !== "canceled") {
        throw new Error("Pilot access grant has already been used");
      }
    }
    const sessionId = await ctx.db.insert("enrollmentSessions", {
      studentId,
      sessionTokenHash,
      sessionTokenExpiresAt: now + SESSION_TOKEN_TTL_MS,
      noticeVersion,
      noticeAcknowledgedAt: args.noticeAcknowledgedAt,
      noticeAcknowledgedAtServer: now,
      authorizationReference: optionalAuthorizationReference(args.authorizationReference),
      status: "created",
      sourceName: optionalMetadata(args.sourceName, "Source name"),
      deviceLabel: optionalMetadata(args.deviceLabel, "Device label"),
      frameCount: 0,
      acceptedCount: 0,
      targetCount,
      savedEmbeddingCount: 0,
      templateEmbeddingCount: 0,
      sourceMediaState: "pending",
      sourceMediaExpectedCount: 0,
      sourceMediaVerifiedCount: 0,
      sourceMediaUpdatedAt: now,
      createdAt: now,
      updatedAt: now,
    });
    await ctx.db.patch(grant._id, { consumedAt: now, sessionId });
    return {
      sessionId,
      sessionToken: args.sessionToken,
      expiresAt: now + SESSION_TOKEN_TTL_MS,
    } satisfies SessionCapability & { sessionId: typeof sessionId };
  },
});

export const redeemPilotAccessCode = mutation({
  args: { accessCode: v.string() },
  handler: async (ctx, args) => {
    requirePilotAccessCode(args.accessCode);
    const now = Date.now();
    const accessToken = randomCapability();
    await ctx.db.insert("pilotAccessGrants", {
      tokenHash: await hashCapability(accessToken),
      expiresAt: now + PILOT_ACCESS_GRANT_TTL_MS,
      createdAt: now,
    });
    return { accessToken, expiresAt: now + PILOT_ACCESS_GRANT_TTL_MS };
  },
});

export const getSessionStatus = query({
  args: { sessionId: v.id("enrollmentSessions"), sessionToken: v.string() },
  handler: async (ctx, args) => {
    const session = await requireSessionCapability(ctx, args.sessionId, args.sessionToken);
    return {
      status: session.status,
      frameCount: session.frameCount,
      acceptedCount: session.acceptedCount,
      targetCount: session.targetCount,
      savedEmbeddingCount: session.savedEmbeddingCount,
      templateEmbeddingCount: session.templateEmbeddingCount,
      qualityScore: session.qualityScore,
      latestRejectionReason: session.latestRejectionReason,
      error: session.error,
      updatedAt: session.updatedAt,
    };
  },
});

export const authorizeSession = internalQuery({
  args: { sessionId: v.id("enrollmentSessions"), sessionToken: v.string() },
  handler: async (ctx, args) => {
    await requireSessionCapability(ctx, args.sessionId, args.sessionToken);
    return true;
  },
});

export const listUploadedSessionsForWorker = query({
  args: {
    workerToken: v.string(),
    limit: v.optional(v.number()),
    now: v.number(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const limit = Math.max(1, Math.min(args.limit ?? 5, 20));
    const uploaded = await ctx.db
      .query("enrollmentSessions")
      .withIndex("by_status", (q) => q.eq("status", "uploaded"))
      .order("asc")
      .take(limit);
    if (uploaded.length >= limit) return uploaded;

    const staleBefore = args.now - PROCESSING_CLAIM_TIMEOUT_MS;
    const staleProcessing = await ctx.db
      .query("enrollmentSessions")
      .withIndex("by_status_processing_started_at", (q) =>
        q.eq("status", "processing").lt("processingStartedAt", staleBefore),
      )
      .order("asc")
      .take(limit - uploaded.length);
    return [...uploaded, ...staleProcessing];
  },
});

/**
 * Completed sessions are retained so a model checkpoint migration can rebuild
 * embeddings from the original curated frames.  This is intentionally a
 * worker-only listing: browser clients should use the bounded UI query above.
 */
export const listCompletedSessionsForWorker = query({
  args: {
    workerToken: v.string(),
    limit: v.optional(v.number()),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    return await ctx.db
      .query("enrollmentSessions")
      .withIndex("by_status", (q) => q.eq("status", "completed"))
      .order("desc")
      .take(Math.max(1, Math.min(args.limit ?? 100, 500)));
  },
});

export const getSessionForWorker = query({
  args: {
    sessionId: v.id("enrollmentSessions"),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) return null;
    const frames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    return {
      ...session,
      frames: frames
        .filter((frame) => frame.uploaded)
        .sort((a, b) => (a.timestampMs ?? 0) - (b.timestampMs ?? 0)),
    };
  },
});

export const markFramesUploaded = mutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    sessionToken: v.string(),
    frames: v.array(v.object({
      objectKey: v.string(),
      sizeBytes: v.number(),
      sha256: v.string(),
      processingObjectKey: v.optional(v.string()),
      processingSizeBytes: v.optional(v.number()),
      processingSha256: v.optional(v.string()),
    })),
  },
  handler: async (ctx, args) => {
    const now = Date.now();
    const session = await requireSessionCapability(ctx, args.sessionId, args.sessionToken);
    // Treat a repeated manifest as safe recovery if the client lost the first
    // mutation response before the worker claimed the uploaded session.
    if (session.status !== "created" && session.status !== "uploading" && session.status !== "uploaded") {
      throw new Error(`Enrollment session cannot accept uploaded frames (status=${session.status})`);
    }
    if (!Number.isInteger(session.targetCount) || args.frames.length !== session.targetCount || args.frames.length > MAX_TARGET_COUNT) {
      throw new Error("Uploaded frame count does not match the session target");
    }
    const sessionPrefix = `enrollment/${args.sessionId}/`;
    const reservedFrames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    if (!reservedFrames.length || args.frames.length !== reservedFrames.length) {
      throw new Error("Uploaded frame manifest does not match the reserved session");
    }
    const seen = new Set<string>();
    for (const frame of args.frames) {
      if (!frame.objectKey.startsWith(sessionPrefix) || seen.has(frame.objectKey)) {
        throw new Error("Uploaded frame manifest contains an invalid or duplicate object key");
      }
      if (
        !Number.isInteger(frame.sizeBytes)
        || frame.sizeBytes <= 0
        || frame.sizeBytes > MAX_ENROLLMENT_FRAME_BYTES
      ) {
        throw new Error("Uploaded frame size is invalid");
      }
      if (!/^[a-f0-9]{64}$/i.test(frame.sha256)) {
        throw new Error("Uploaded frame SHA-256 is invalid");
      }
      seen.add(frame.objectKey);
      const existing = await ctx.db
        .query("enrollmentFrames")
        .withIndex("by_object_key", (q) => q.eq("objectKey", frame.objectKey))
        .unique();
      if (!existing || existing.sessionId !== args.sessionId) {
        throw new Error("Uploaded frame does not belong to the requested session");
      }
      const processingExpected = Boolean(existing.processingObjectKey);
      const processingProvided = Boolean(frame.processingObjectKey);
      if (processingExpected !== processingProvided) {
        throw new Error("Uploaded processing-frame manifest does not match the reserved session");
      }
      if (frame.processingObjectKey) {
        if (
          frame.processingObjectKey !== existing.processingObjectKey
          || !frame.processingObjectKey.startsWith(sessionPrefix)
          || frame.processingObjectKey === frame.objectKey
        ) {
          throw new Error("Uploaded processing-frame object key is invalid");
        }
        if (
          !Number.isInteger(frame.processingSizeBytes)
          || Number(frame.processingSizeBytes) <= 0
          || Number(frame.processingSizeBytes) > MAX_PROCESSING_FRAME_BYTES
        ) {
          throw new Error("Uploaded processing-frame size is invalid");
        }
        if (!frame.processingSha256 || !/^[a-f0-9]{64}$/i.test(frame.processingSha256)) {
          throw new Error("Uploaded processing-frame SHA-256 is invalid");
        }
      }
      await ctx.db.patch(existing._id, {
        uploaded: true,
        uploadedAt: now,
        sizeBytes: frame.sizeBytes,
        sha256: frame.sha256.toLowerCase(),
        processingSizeBytes: frame.processingSizeBytes,
        processingSha256: frame.processingSha256?.toLowerCase(),
        processingUploadedAt: frame.processingObjectKey ? now : undefined,
        verifiedAt: undefined,
        verifiedSizeBytes: undefined,
        verificationError: undefined,
      });
    }
    const allKeys = new Set(reservedFrames.map((frame) => frame.objectKey));
    if (allKeys.size !== seen.size || [...allKeys].some((key) => !seen.has(key))) {
      throw new Error("Uploaded frame manifest is incomplete");
    }
    await ctx.db.patch(args.sessionId, {
      status: "uploaded",
      uploadedAt: now,
      updatedAt: now,
      frameCount: args.frames.length,
      sourceMediaState: "pending_verification",
      sourceMediaExpectedCount: args.frames.length,
      sourceMediaVerifiedCount: 0,
      sourceMediaManifestHash: undefined,
      sourceMediaLastAuditAt: undefined,
      sourceMediaLastError: undefined,
      sourceMediaUpdatedAt: now,
    });
  },
});

export const claimUploadedSessionForWorker = mutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    claimId: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const claimId = args.claimId.trim();
    if (claimId.length < 16 || claimId.length > 128) {
      throw new Error("Invalid enrollment processing claim");
    }
    const session = await ctx.db.get(args.sessionId);
    if (!session) return { claimed: false, status: "missing" };
    const now = Date.now();
    const processingSince = session.processingStartedAt ?? session.updatedAt;
    const reclaimed =
      session.status === "processing"
      && processingSince <= now - PROCESSING_CLAIM_TIMEOUT_MS;
    if (session.status !== "uploaded" && !reclaimed) {
      return { claimed: false, status: session.status };
    }
    await ctx.db.patch(args.sessionId, {
      status: "processing",
      processingStartedAt: now,
      processingClaimId: claimId,
      updatedAt: now,
      error: undefined,
      latestRejectionReason: undefined,
    });
    return { claimed: true, status: "processing", reclaimed };
  },
});

export const renewProcessingClaimForWorker = mutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    claimId: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) return { renewed: false, status: "missing" };
    if (
      session.status !== "processing"
      || !session.processingClaimId
      || args.claimId !== session.processingClaimId
    ) {
      return { renewed: false, status: session.status };
    }
    const now = Date.now();
    await ctx.db.patch(args.sessionId, {
      processingStartedAt: now,
      updatedAt: now,
    });
    return { renewed: true, status: "processing" };
  },
});

export const updateProcessingStatus = mutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    status: v.union(v.literal("completed"), v.literal("failed")),
    acceptedCount: v.optional(v.number()),
    savedEmbeddingCount: v.optional(v.number()),
    templateEmbeddingCount: v.optional(v.number()),
    qualityScore: v.optional(v.number()),
    latestRejectionReason: v.optional(v.string()),
    error: v.optional(v.string()),
    processingClaimId: v.optional(v.string()),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) throw new Error("Enrollment session not found");
    if (
      session.status !== "processing"
      || !session.processingClaimId
      || args.processingClaimId !== session.processingClaimId
    ) {
      throw new Error("Enrollment processing claim does not own this session");
    }
    if (args.status === "completed") {
      const sourceState = session.sourceMediaState;
      if (sourceState !== "verified" && sourceState !== "purged") {
        throw new Error(
          `Cannot complete enrollment before source media verification (state=${sourceState ?? "unknown"})`,
        );
      }
    }
    const now = Date.now();
    const patch: any = {
      status: args.status,
      updatedAt: now,
    };
    if (args.acceptedCount !== undefined) patch.acceptedCount = args.acceptedCount;
    if (args.savedEmbeddingCount !== undefined) patch.savedEmbeddingCount = args.savedEmbeddingCount;
    if (args.templateEmbeddingCount !== undefined) patch.templateEmbeddingCount = args.templateEmbeddingCount;
    if (args.qualityScore !== undefined) patch.qualityScore = args.qualityScore;
    if (args.latestRejectionReason !== undefined) patch.latestRejectionReason = args.latestRejectionReason;
    if (args.error !== undefined) patch.error = args.error;
    patch.completedAt = now;
    patch.processingClaimId = undefined;
    await ctx.db.patch(args.sessionId, patch);
  },
});

export const retrySessionForWorker = mutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    claimId: v.optional(v.string()),
    force: v.optional(v.boolean()),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) throw new Error("Enrollment session not found");
    if (session.status !== "failed" && session.status !== "processing") {
      throw new Error(`Only failed or interrupted sessions can be retried (status=${session.status})`);
    }
    if (
      session.status === "processing"
      && !args.force
      && (!session.processingClaimId || args.claimId !== session.processingClaimId)
    ) {
      throw new Error("Enrollment processing claim does not own this retry");
    }
    await ctx.db.patch(args.sessionId, {
      status: "uploaded",
      error: undefined,
      latestRejectionReason: undefined,
      completedAt: undefined,
      processingStartedAt: undefined,
      processingClaimId: undefined,
      updatedAt: Date.now(),
    });
    return { retried: true };
  },
});
