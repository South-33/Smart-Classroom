import { v } from "convex/values";
import { mutation, query } from "./_generated/server";
import { sessionStatus } from "./schema";

const PROCESSING_CLAIM_TIMEOUT_MS = 10 * 60 * 1000;
const MAX_TARGET_COUNT = 64;
const MAX_LABEL_LENGTH = 128;
const MAX_METADATA_LENGTH = 256;

function requireWorkerToken(token: string | undefined) {
  const expectedToken = process.env.MODEL_WORKER_TOKEN;
  if (!expectedToken || token !== expectedToken) throw new Error("Invalid worker token");
}

function optionalMetadata(value: string | undefined, field: string): string | undefined {
  const trimmed = value?.trim();
  if (trimmed && trimmed.length > MAX_METADATA_LENGTH) throw new Error(`${field} is too long`);
  return trimmed || undefined;
}

export const createSession = mutation({
  args: {
    workerToken: v.string(),
    participantLabel: v.string(),
    sourceName: v.optional(v.string()),
    deviceLabel: v.optional(v.string()),
    targetCount: v.optional(v.number()),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const participantLabel = args.participantLabel.trim();
    if (!participantLabel || participantLabel.length > MAX_LABEL_LENGTH) {
      throw new Error(`Participant label must be 1-${MAX_LABEL_LENGTH} characters`);
    }
    const targetCount = args.targetCount ?? 24;
    if (!Number.isInteger(targetCount) || targetCount < 1 || targetCount > MAX_TARGET_COUNT) {
      throw new Error(`Target count must be an integer between 1 and ${MAX_TARGET_COUNT}`);
    }
    const now = Date.now();
    return await ctx.db.insert("researchEnrollmentSessions", {
      participantLabel,
      status: "created",
      sourceName: optionalMetadata(args.sourceName, "Source name"),
      deviceLabel: optionalMetadata(args.deviceLabel, "Device label"),
      frameCount: 0,
      acceptedCount: 0,
      targetCount,
      sourceMediaState: "pending",
      sourceMediaExpectedCount: 0,
      sourceMediaVerifiedCount: 0,
      sourceMediaUpdatedAt: now,
      createdAt: now,
      updatedAt: now,
    });
  },
});

export const getSession = query({
  args: { sessionId: v.id("researchEnrollmentSessions"), workerToken: v.string() },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) return null;
    const benchmark = await ctx.db
      .query("researchEnrollmentBenchmarks")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .order("desc")
      .first();
    return {
      ...session,
      benchmark: benchmark
        ? {
            reportVersion: benchmark.reportVersion,
            embeddingBackend: benchmark.embeddingBackend,
            frameCount: benchmark.frameCount,
            strategyCount: benchmark.strategyCount,
            processingMs: benchmark.processingMs,
            createdAt: benchmark.createdAt,
          }
        : null,
    };
  },
});

export const getBenchmark = query({
  args: { sessionId: v.id("researchEnrollmentSessions"), workerToken: v.string() },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session || session.status !== "completed") return null;
    const benchmark = await ctx.db
      .query("researchEnrollmentBenchmarks")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .order("desc")
      .first();
    if (!benchmark) return null;
    return {
      reportVersion: benchmark.reportVersion,
      embeddingBackend: benchmark.embeddingBackend,
      reportJson: benchmark.reportJson,
      frameCount: benchmark.frameCount,
      strategyCount: benchmark.strategyCount,
      processingMs: benchmark.processingMs,
      createdAt: benchmark.createdAt,
    };
  },
});

export const listUploadedSessionsForWorker = query({
  args: { workerToken: v.string(), limit: v.optional(v.number()), now: v.number() },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const limit = Math.max(1, Math.min(args.limit ?? 2, 10));
    const uploaded = await ctx.db
      .query("researchEnrollmentSessions")
      .withIndex("by_status", (q) => q.eq("status", "uploaded"))
      .order("asc")
      .take(limit);
    if (uploaded.length >= limit) return uploaded;
    const staleBefore = args.now - PROCESSING_CLAIM_TIMEOUT_MS;
    const stale = await ctx.db
      .query("researchEnrollmentSessions")
      .withIndex("by_status_processing_started_at", (q) =>
        q.eq("status", "processing").lt("processingStartedAt", staleBefore),
      )
      .order("asc")
      .take(limit - uploaded.length);
    return [...uploaded, ...stale];
  },
});

export const getSessionForWorker = query({
  args: { sessionId: v.id("researchEnrollmentSessions"), workerToken: v.string() },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) return null;
    const frames = await ctx.db
      .query("researchEnrollmentFrames")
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
    sessionId: v.id("researchEnrollmentSessions"),
    workerToken: v.string(),
    frames: v.array(v.object({
      objectKey: v.string(),
      sizeBytes: v.number(),
      sha256: v.string(),
    })),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) throw new Error("Research enrollment session not found");
    if (session.status !== "created" && session.status !== "uploading") {
      throw new Error(`Research session cannot accept uploads (status=${session.status})`);
    }
    const reserved = await ctx.db
      .query("researchEnrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    if (
      !reserved.length
      || reserved.length !== args.frames.length
      || args.frames.length !== session.targetCount
      || args.frames.length > MAX_TARGET_COUNT
    ) {
      throw new Error("Uploaded frame manifest does not match the reserved research session");
    }
    const prefix = `research-enrollment/${args.sessionId}/`;
    const expectedKeys = new Set(reserved.map((frame) => frame.objectKey));
    const seen = new Set<string>();
    const now = Date.now();
    for (const frame of args.frames) {
      if (!frame.objectKey.startsWith(prefix) || !expectedKeys.has(frame.objectKey) || seen.has(frame.objectKey)) {
        throw new Error("Research frame manifest contains an invalid object key");
      }
      if (!Number.isInteger(frame.sizeBytes) || frame.sizeBytes <= 0) throw new Error("Invalid research frame size");
      if (!/^[a-f0-9]{64}$/i.test(frame.sha256)) throw new Error("Invalid research frame SHA-256");
      const existing = await ctx.db
        .query("researchEnrollmentFrames")
        .withIndex("by_object_key", (q) => q.eq("objectKey", frame.objectKey))
        .unique();
      if (!existing || existing.sessionId !== args.sessionId) throw new Error("Research frame ownership mismatch");
      seen.add(frame.objectKey);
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
    if (seen.size !== expectedKeys.size) throw new Error("Research frame manifest is incomplete");
    await ctx.db.patch(args.sessionId, {
      status: "uploaded",
      frameCount: args.frames.length,
      uploadedAt: now,
      updatedAt: now,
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
    sessionId: v.id("researchEnrollmentSessions"),
    claimId: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const claimId = args.claimId.trim();
    if (claimId.length < 16 || claimId.length > 128) throw new Error("Invalid research processing claim");
    const session = await ctx.db.get(args.sessionId);
    if (!session) return { claimed: false, status: "missing" };
    const now = Date.now();
    const processingSince = session.processingStartedAt ?? session.updatedAt;
    const reclaimed = session.status === "processing" && processingSince <= now - PROCESSING_CLAIM_TIMEOUT_MS;
    if (session.status !== "uploaded" && !reclaimed) return { claimed: false, status: session.status };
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
    sessionId: v.id("researchEnrollmentSessions"),
    claimId: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) return { renewed: false, status: "missing" };
    if (session.status !== "processing" || session.processingClaimId !== args.claimId) {
      return { renewed: false, status: session.status };
    }
    const now = Date.now();
    await ctx.db.patch(args.sessionId, { processingStartedAt: now, updatedAt: now });
    return { renewed: true, status: "processing" };
  },
});

export const updateProcessingStatus = mutation({
  args: {
    sessionId: v.id("researchEnrollmentSessions"),
    status: sessionStatus,
    processingClaimId: v.optional(v.string()),
    acceptedCount: v.optional(v.number()),
    qualityScore: v.optional(v.number()),
    reportVersion: v.optional(v.string()),
    reportStrategyCount: v.optional(v.number()),
    embeddingBackend: v.optional(v.string()),
    latestRejectionReason: v.optional(v.string()),
    error: v.optional(v.string()),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) throw new Error("Research enrollment session not found");
    if (["completed", "failed"].includes(args.status)) {
      if (session.status !== "processing" || !session.processingClaimId || args.processingClaimId !== session.processingClaimId) {
        throw new Error("Research processing claim does not own this session");
      }
    }
    if (args.status === "completed" && session.sourceMediaState !== "verified") {
      throw new Error(`Cannot complete research session before source verification (state=${session.sourceMediaState ?? "unknown"})`);
    }
    const now = Date.now();
    const patch: Record<string, unknown> = { status: args.status, updatedAt: now };
    if (args.acceptedCount !== undefined) patch.acceptedCount = args.acceptedCount;
    if (args.qualityScore !== undefined) patch.qualityScore = args.qualityScore;
    if (args.reportVersion !== undefined) patch.reportVersion = args.reportVersion;
    if (args.reportStrategyCount !== undefined) patch.reportStrategyCount = args.reportStrategyCount;
    if (args.embeddingBackend !== undefined) patch.embeddingBackend = args.embeddingBackend;
    if (args.latestRejectionReason !== undefined) patch.latestRejectionReason = args.latestRejectionReason;
    if (args.error !== undefined) patch.error = args.error;
    if (["completed", "failed", "canceled"].includes(args.status)) {
      patch.completedAt = now;
      patch.processingClaimId = undefined;
    }
    await ctx.db.patch(args.sessionId, patch);
  },
});

export const retrySessionForWorker = mutation({
  args: {
    sessionId: v.id("researchEnrollmentSessions"),
    claimId: v.optional(v.string()),
    force: v.optional(v.boolean()),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session) throw new Error("Research enrollment session not found");
    if (session.status !== "failed" && session.status !== "processing") {
      throw new Error(`Only failed or interrupted research sessions can be retried (status=${session.status})`);
    }
    if (
      session.status === "processing"
      && !args.force
      && (!session.processingClaimId || args.claimId !== session.processingClaimId)
    ) {
      throw new Error("Research processing claim does not own this retry");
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

export const saveBenchmarkForWorker = mutation({
  args: {
    sessionId: v.id("researchEnrollmentSessions"),
    claimId: v.string(),
    reportVersion: v.string(),
    embeddingBackend: v.string(),
    reportJson: v.string(),
    frameCount: v.number(),
    strategyCount: v.number(),
    processingMs: v.number(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const session = await ctx.db.get(args.sessionId);
    if (!session || session.status !== "processing" || session.processingClaimId !== args.claimId) {
      throw new Error("Research processing claim does not own benchmark publication");
    }
    if (
      !Number.isInteger(args.frameCount)
      || args.frameCount < 1
      || args.frameCount > MAX_TARGET_COUNT
      || !Number.isInteger(args.strategyCount)
      || args.strategyCount < 1
      || args.strategyCount > MAX_TARGET_COUNT
      || !Number.isFinite(args.processingMs)
      || args.processingMs < 0
      || args.reportJson.length > 2_000_000
    ) {
      throw new Error("Research benchmark payload is invalid or too large");
    }
    const existing = await ctx.db
      .query("researchEnrollmentBenchmarks")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    for (const item of existing) await ctx.db.delete(item._id);
    const now = Date.now();
    return await ctx.db.insert("researchEnrollmentBenchmarks", {
      sessionId: args.sessionId,
      reportVersion: args.reportVersion,
      embeddingBackend: args.embeddingBackend,
      reportJson: args.reportJson,
      frameCount: args.frameCount,
      strategyCount: args.strategyCount,
      processingMs: args.processingMs,
      createdAt: now,
    });
  },
});
