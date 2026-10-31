import { v } from "convex/values";
import { action, internalAction, internalMutation, internalQuery } from "./_generated/server";
import { internal } from "./_generated/api";
import { frameGuidanceMetadata } from "./enrollmentValidators";

type OptionalFrameFields = {
  poseBucket?: string;
  timestampMs?: number;
  guidance?: Record<string, unknown>;
};

type UploadPlan = {
  uploads: Array<{
    objectKey: string;
    url: string;
    contentType: string;
    expiresIn: number;
    processing?: {
      objectKey: string;
      url: string;
      contentType: string;
      expiresIn: number;
      variant: string;
    };
  }>;
};

type DownloadPlan = {
  downloads: Array<{
    objectKey: string;
    url: string;
    expiresIn: number;
  }>;
};

type SourceVerificationResult = {
  objectKey: string;
  status: "verified" | "missing" | "corrupt";
  sha256?: string;
  sizeBytes?: number;
  error?: string;
};

type SourceVerificationSummary = {
  sourceMediaState: "verified" | "missing" | "corrupt";
  expectedCount: number;
  verifiedCount: number;
  missingCount: number;
  corruptCount: number;
  sourceMediaManifestHash?: string;
};

type SourceVerificationResponse = SourceVerificationSummary & {
  results: SourceVerificationResult[];
};

const MAX_ENROLLMENT_FRAMES = 64;
const PROCESSING_FRAME_VARIANT = "jpeg-max720-v1";

function optionalFrameFields(frame: OptionalFrameFields): OptionalFrameFields {
  const fields: OptionalFrameFields = {};
  if (frame.poseBucket !== undefined) fields.poseBucket = frame.poseBucket;
  if (frame.timestampMs !== undefined) fields.timestampMs = frame.timestampMs;
  if (frame.guidance !== undefined) fields.guidance = frame.guidance;
  return fields;
}

export const claimExpiredEnrollmentCleanup = internalMutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    now: v.number(),
  },
  handler: async (ctx, args) => {
    const session = await ctx.db.get("enrollmentSessions", args.sessionId);
    if (!session || session.sourceMediaState === "purged") {
      return { claimed: false, objectKeys: [] as string[] };
    }
    if (session.status !== "created" && session.status !== "uploading" && session.status !== "canceled") {
      return { claimed: false, objectKeys: [] as string[] };
    }
    if (
      session.status !== "canceled"
      && (!session.sessionTokenExpiresAt || session.sessionTokenExpiresAt > args.now)
    ) {
      return { claimed: false, objectKeys: [] as string[] };
    }

    const frames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    const objectKeys = [...new Set(frames.flatMap((frame) => [
      frame.objectKey,
      ...(frame.processingObjectKey ? [frame.processingObjectKey] : []),
    ]))];
    if (session.status !== "canceled") {
      await ctx.db.patch(args.sessionId, {
        status: "canceled",
        error: "Enrollment session expired before completion",
        updatedAt: args.now,
      });
    }
    return { claimed: true, objectKeys };
  },
});

export const finishExpiredEnrollmentCleanup = internalMutation({
  args: { sessionId: v.id("enrollmentSessions"), now: v.number() },
  handler: async (ctx, args) => {
    const session = await ctx.db.get("enrollmentSessions", args.sessionId);
    if (!session || session.status !== "canceled") return false;
    const frames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    for (const frame of frames) await ctx.db.delete(frame._id);
    await ctx.db.patch(args.sessionId, {
      frameCount: 0,
      sourceMediaState: "purged",
      sourceMediaExpectedCount: 0,
      sourceMediaVerifiedCount: 0,
      sourceMediaUpdatedAt: args.now,
      updatedAt: args.now,
    });
    return true;
  },
});

export const cleanupExpiredEnrollment = internalAction({
  args: { sessionId: v.id("enrollmentSessions") },
  handler: async (ctx, args) => {
    const plan = await ctx.runMutation(internal.r2.claimExpiredEnrollmentCleanup, {
      sessionId: args.sessionId,
      now: Date.now(),
    });
    if (!plan.claimed) return;
    if (plan.objectKeys.length) {
      await ctx.runAction(internal.r2Node.deleteFrameObjects, { objectKeys: plan.objectKeys });
    }
    await ctx.runMutation(internal.r2.finishExpiredEnrollmentCleanup, {
      sessionId: args.sessionId,
      now: Date.now(),
    });
  },
});

export const reserveFrames = internalMutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    frames: v.array(v.object({
      objectKey: v.string(),
      contentType: v.string(),
      processingObjectKey: v.optional(v.string()),
      processingContentType: v.optional(v.string()),
      processingVariant: v.optional(v.string()),
      poseBucket: v.optional(v.string()),
      timestampMs: v.optional(v.number()),
      guidance: v.optional(frameGuidanceMetadata),
    })),
  },
  handler: async (ctx, args): Promise<void> => {
    const now = Date.now();
    const session = await ctx.db.get("enrollmentSessions", args.sessionId);
    if (!session) throw new Error("Enrollment session not found");
    if (!Number.isInteger(session.targetCount) || args.frames.length !== session.targetCount || args.frames.length > MAX_ENROLLMENT_FRAMES) {
      throw new Error("Enrollment frame count does not match the session target");
    }
    // An uploaded session may still be retried safely until the worker claims
    // it. This closes the lost-response window after markFramesUploaded.
    if (session.status !== "created" && session.status !== "uploading" && session.status !== "uploaded") {
      throw new Error(`Enrollment session cannot accept a new upload (status=${session.status})`);
    }
    for (const frame of args.frames) {
      const existing = await ctx.db
        .query("enrollmentFrames")
        .withIndex("by_object_key", (q) => q.eq("objectKey", frame.objectKey))
        .unique();
      if (existing) {
        if (existing.sessionId !== args.sessionId) {
          throw new Error("Enrollment object key is already owned by another session");
        }
        await ctx.db.patch(existing._id, {
          contentType: frame.contentType,
          processingObjectKey: frame.processingObjectKey,
          processingContentType: frame.processingContentType,
          processingVariant: frame.processingVariant,
          processingSizeBytes: undefined,
          processingSha256: undefined,
          processingUploadedAt: undefined,
          ...optionalFrameFields(frame),
          uploaded: false,
          verifiedAt: undefined,
          verificationError: undefined,
        });
        continue;
      }
      await ctx.db.insert("enrollmentFrames", {
        sessionId: args.sessionId,
        objectKey: frame.objectKey,
        contentType: frame.contentType,
        processingObjectKey: frame.processingObjectKey,
        processingContentType: frame.processingContentType,
        processingVariant: frame.processingVariant,
        ...optionalFrameFields(frame),
        uploaded: false,
        createdAt: now,
      });
    }
    await ctx.db.patch(args.sessionId, {
      status: "uploading",
      frameCount: args.frames.length,
      sourceMediaExpectedCount: args.frames.length,
      sourceMediaVerifiedCount: 0,
      sourceMediaState: "pending",
      updatedAt: now,
    });
  },
});

export const frameManifestForVerification = internalQuery({
  args: { sessionId: v.id("enrollmentSessions") },
  handler: async (ctx, args) => {
    const session = await ctx.db.get(args.sessionId);
    if (!session) throw new Error("Enrollment session not found");
    const frames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    return {
      sourceMediaState: session.sourceMediaState,
      frames: frames
        .filter((frame) => frame.uploaded)
        .map((frame) => ({
          objectKey: frame.objectKey,
          expectedSha256: frame.sha256,
          expectedSizeBytes: frame.sizeBytes,
        })),
    };
  },
});

export const recordSourceMediaVerification = internalMutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    manifestHash: v.optional(v.string()),
    results: v.array(v.object({
      objectKey: v.string(),
      status: v.union(v.literal("verified"), v.literal("missing"), v.literal("corrupt")),
      sha256: v.optional(v.string()),
      sizeBytes: v.optional(v.number()),
      error: v.optional(v.string()),
    })),
  },
  handler: async (ctx, args): Promise<SourceVerificationSummary> => {
    const now = Date.now();
    const frames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    const byKey = new Map(args.results.map((result) => [result.objectKey, result]));
    let verifiedCount = 0;
    let missingCount = 0;
    let corruptCount = 0;
    for (const frame of frames) {
      const result = byKey.get(frame.objectKey);
      if (!result) {
        missingCount += 1;
        await ctx.db.patch(frame._id, {
          verifiedAt: now,
          verificationError: "verification_missing_result",
        });
        continue;
      }
      if (result.status === "verified") {
        verifiedCount += 1;
        await ctx.db.patch(frame._id, {
          sha256: result.sha256 ?? frame.sha256,
          verifiedSizeBytes: result.sizeBytes,
          verifiedAt: now,
          verificationError: undefined,
        });
      } else {
        if (result.status === "missing") missingCount += 1;
        else corruptCount += 1;
        await ctx.db.patch(frame._id, {
          verifiedSizeBytes: result.sizeBytes,
          verifiedAt: now,
          verificationError: result.error ?? result.status,
        });
      }
    }
    const expectedCount = frames.length;
    const state = expectedCount > 0 && verifiedCount === expectedCount
      ? "verified"
      : missingCount > 0
        ? "missing"
        : "corrupt";
    const lastError = missingCount || corruptCount
      ? `missing=${missingCount}, corrupt=${corruptCount}`
      : undefined;
    await ctx.db.patch(args.sessionId, {
      sourceMediaState: state,
      sourceMediaExpectedCount: expectedCount,
      sourceMediaVerifiedCount: verifiedCount,
      sourceMediaManifestHash: state === "verified" ? args.manifestHash : undefined,
      sourceMediaLastAuditAt: now,
      sourceMediaLastError: lastError,
      sourceMediaUpdatedAt: now,
    });
    return {
      sourceMediaState: state,
      expectedCount,
      verifiedCount,
      missingCount,
      corruptCount,
      sourceMediaManifestHash: state === "verified" ? args.manifestHash : undefined,
    };
  },
});

export const createFrameUploadUrls = action({
  args: {
    sessionId: v.id("enrollmentSessions"),
    sessionToken: v.string(),
    frames: v.array(v.object({
      contentType: v.string(),
      processingContentType: v.optional(v.string()),
      processingVariant: v.optional(v.string()),
      poseBucket: v.optional(v.string()),
      timestampMs: v.optional(v.number()),
      guidance: v.optional(frameGuidanceMetadata),
    })),
  },
  handler: async (ctx, args): Promise<UploadPlan> => {
    if (!args.frames.length || args.frames.length > MAX_ENROLLMENT_FRAMES) {
      throw new Error(`Enrollment must contain 1-${MAX_ENROLLMENT_FRAMES} frames`);
    }
    for (const frame of args.frames) {
      const hasProcessingType = Boolean(frame.processingContentType);
      const hasProcessingVariant = Boolean(frame.processingVariant);
      if (hasProcessingType !== hasProcessingVariant) {
        throw new Error("Processing frame content type and variant must be supplied together");
      }
      if (
        hasProcessingType
        && (
          frame.processingContentType !== "image/jpeg"
          || frame.processingVariant !== PROCESSING_FRAME_VARIANT
        )
      ) {
        throw new Error("Unsupported enrollment processing-frame contract");
      }
    }
    await ctx.runQuery(internal.enrollment.authorizeSession, {
      sessionId: args.sessionId,
      sessionToken: args.sessionToken,
    });
    const extensionFor = (contentType: string) => {
      if (contentType === "image/png") return "png";
      return "jpg";
    };
    const frameRecords = args.frames.map((frame, index) => {
      const objectKey = (
        `enrollment/${args.sessionId}/${String(index).padStart(3, "0")}.`
        + extensionFor(frame.contentType)
      );
      const processingObjectKey = frame.processingContentType
        ? `enrollment/${args.sessionId}/${String(index).padStart(3, "0")}.process.jpg`
        : undefined;
      return {
        objectKey,
        contentType: frame.contentType,
        processingObjectKey,
        processingContentType: frame.processingContentType,
        processingVariant: frame.processingVariant,
        ...optionalFrameFields(frame),
      };
    });

    await ctx.runMutation(internal.r2.reserveFrames, {
      sessionId: args.sessionId,
      frames: frameRecords,
    });

    const flatObjects = frameRecords.flatMap((frame) => [
      { objectKey: frame.objectKey, contentType: frame.contentType },
      ...(frame.processingObjectKey && frame.processingContentType
        ? [{
          objectKey: frame.processingObjectKey,
          contentType: frame.processingContentType,
        }]
        : []),
    ]);
    const signed = await ctx.runAction(internal.r2Node.createFrameUploadUrls, {
      frames: flatObjects,
    }) as { uploads: Array<{ objectKey: string; url: string; contentType: string; expiresIn: number }> };
    const byKey = new Map(signed.uploads.map((upload) => [upload.objectKey, upload]));
    return {
      uploads: frameRecords.map((frame) => {
        const source = byKey.get(frame.objectKey);
        if (!source) throw new Error("Source frame upload URL is missing");
        const processing = frame.processingObjectKey
          ? byKey.get(frame.processingObjectKey)
          : undefined;
        if (frame.processingObjectKey && !processing) {
          throw new Error("Processing frame upload URL is missing");
        }
        return {
          ...source,
          ...(processing && frame.processingVariant
            ? { processing: { ...processing, variant: frame.processingVariant } }
            : {}),
        };
      }),
    } satisfies UploadPlan;
  },
});

export const createFrameDownloadUrls = action({
  args: {
    sessionId: v.id("enrollmentSessions"),
    objectKeys: v.array(v.string()),
    workerToken: v.string(),
  },
  handler: async (_ctx, args): Promise<DownloadPlan> => {
    const expectedToken = process.env.MODEL_WORKER_TOKEN;
    if (!expectedToken || args.workerToken !== expectedToken) {
      throw new Error("Invalid worker token");
    }
    if (!args.objectKeys.length || args.objectKeys.length > MAX_ENROLLMENT_FRAMES) {
      throw new Error(`At least one and at most ${MAX_ENROLLMENT_FRAMES} frames are required`);
    }
    const prefix = `enrollment/${args.sessionId}/`;
    for (const objectKey of args.objectKeys) {
      if (!objectKey.startsWith(prefix)) {
        throw new Error("Frame object key does not belong to the requested session");
      }
    }
    return await _ctx.runAction(internal.r2Node.createFrameDownloadUrls, {
      objectKeys: args.objectKeys,
    }) as DownloadPlan;
  },
});

export const verifySourceMediaForWorker = action({
  args: {
    sessionId: v.id("enrollmentSessions"),
    workerToken: v.string(),
  },
  handler: async (ctx, args): Promise<SourceVerificationResponse> => {
    const expectedToken = process.env.MODEL_WORKER_TOKEN;
    if (!expectedToken || args.workerToken !== expectedToken) {
      throw new Error("Invalid worker token");
    }
    const manifest: { frames: Array<{ objectKey: string; expectedSha256?: string; expectedSizeBytes?: number }> } = await ctx.runQuery(internal.r2.frameManifestForVerification, {
      sessionId: args.sessionId,
    });
    if (!manifest.frames.length) throw new Error("Enrollment session has no uploaded source frames");
    const verification: { results: SourceVerificationResult[] } = await ctx.runAction(internal.r2Node.verifyFrameObjects, {
      frames: manifest.frames,
    });
    const sortedResults: SourceVerificationResult[] = [...verification.results].sort((a, b) => a.objectKey.localeCompare(b.objectKey));
    const manifestHash: string | undefined = sortedResults.every((result: SourceVerificationResult) => result.status === "verified")
      ? await ctx.runAction(internal.r2Node.hashVerificationManifest, { results: sortedResults })
      : undefined;
    const summary: SourceVerificationSummary = await ctx.runMutation(internal.r2.recordSourceMediaVerification, {
      sessionId: args.sessionId,
      manifestHash,
      results: verification.results,
    });
    return { ...summary, results: verification.results };
  },
});
