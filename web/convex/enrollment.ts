import { v } from "convex/values";
import { mutation, query } from "./_generated/server";
import { sessionStatus } from "./schema";

const PROCESSING_CLAIM_TIMEOUT_MS = 10 * 60 * 1000;
const DEFAULT_TARGET_COUNT = 7;
const MAX_TARGET_COUNT = 64;
const MAX_LABEL_LENGTH = 128;
const MAX_METADATA_LENGTH = 256;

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
    const now = Date.now();
    return await ctx.db.insert("enrollmentSessions", {
      studentId,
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
  },
});

export const getSessionStatus = query({
  args: { sessionId: v.id("enrollmentSessions") },
  handler: async (ctx, args) => {
    const session = await ctx.db.get("enrollmentSessions", args.sessionId);
    if (!session) return null;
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
    frames: v.array(v.object({
      objectKey: v.string(),
      sizeBytes: v.number(),
      sha256: v.string(),
    })),
  },
  handler: async (ctx, args) => {
    const now = Date.now();
    const session = await ctx.db.get("enrollmentSessions", args.sessionId);
    if (!session) throw new Error("Enrollment session not found");
    if (session.status !== "created" && session.status !== "uploading") {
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
      if (!Number.isInteger(frame.sizeBytes) || frame.sizeBytes <= 0) {
        throw new Error("Uploaded frame size must be a positive integer");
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
      await ctx.db.patch(existing._id, {
        uploaded: true,
        uploadedAt: now,
        sizeBytes: frame.sizeBytes,
        sha256: frame.sha256.toLowerCase(),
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
    status: sessionStatus,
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
    if (args.status === "processing") {
      if (session.status !== "uploaded" || !args.processingClaimId?.trim()) {
        throw new Error("Enrollment session could not be claimed for processing");
      }
    } else if (["completed", "failed"].includes(args.status)) {
      if (
        session.status !== "processing"
        || !session.processingClaimId
        || args.processingClaimId !== session.processingClaimId
      ) {
        throw new Error("Enrollment processing claim does not own this session");
      }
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
    if (args.status === "processing") {
      patch.processingStartedAt = now;
      patch.processingClaimId = args.processingClaimId;
    }
    if (["completed", "failed", "canceled"].includes(args.status)) {
      patch.completedAt = now;
      patch.processingClaimId = undefined;
    }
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
