import { v } from "convex/values";
import { action, internalMutation, internalQuery } from "./_generated/server";
import { internal } from "./_generated/api";

const MAX_RESEARCH_FRAMES = 64;

const frameGuidanceMetadata = v.object({
  poseBucket: v.optional(v.string()),
  yaw: v.optional(v.number()),
  pitch: v.optional(v.number()),
  roll: v.optional(v.number()),
  centerOffset: v.optional(v.number()),
  scale: v.optional(v.number()),
  brightnessMean: v.optional(v.number()),
  brightnessStd: v.optional(v.number()),
  blurScore: v.optional(v.number()),
  stability: v.optional(v.number()),
  faceCount: v.optional(v.number()),
  guideOk: v.optional(v.boolean()),
  holdProgress: v.optional(v.number()),
  relativeYaw: v.optional(v.number()),
  relativePitch: v.optional(v.number()),
  relativeRoll: v.optional(v.number()),
  neutralCalibrated: v.optional(v.boolean()),
  captureEligible: v.optional(v.boolean()),
  poseTrusted: v.optional(v.boolean()),
  phase: v.optional(v.string()),
  sequenceProgress: v.optional(v.number()),
  qualityScore: v.optional(v.number()),
});

type OptionalFrameFields = {
  poseBucket?: string;
  timestampMs?: number;
  guidance?: Record<string, unknown>;
};

type VerificationResult = {
  objectKey: string;
  status: "verified" | "missing" | "corrupt";
  sha256?: string;
  sizeBytes?: number;
  error?: string;
};

type UploadPlan = {
  uploads: Array<{
    objectKey: string;
    url: string;
    contentType: string;
    expiresIn: number;
  }>;
};

type DownloadPlan = {
  downloads: Array<{
    objectKey: string;
    url: string;
    expiresIn: number;
  }>;
};

type VerificationSummary = {
  sourceMediaState: "verified" | "missing" | "corrupt";
  expectedCount: number;
  verifiedCount: number;
  missingCount: number;
  corruptCount: number;
  sourceMediaManifestHash?: string;
};

type VerificationResponse = VerificationSummary & { results: VerificationResult[] };

function requireWorkerToken(token: string | undefined) {
  const expectedToken = process.env.MODEL_WORKER_TOKEN;
  if (!expectedToken || token !== expectedToken) throw new Error("Invalid worker token");
}

function optionalFrameFields(frame: OptionalFrameFields): OptionalFrameFields {
  const fields: OptionalFrameFields = {};
  if (frame.poseBucket !== undefined) fields.poseBucket = frame.poseBucket;
  if (frame.timestampMs !== undefined) fields.timestampMs = frame.timestampMs;
  if (frame.guidance !== undefined) fields.guidance = frame.guidance;
  return fields;
}

export const reserveFrames = internalMutation({
  args: {
    sessionId: v.id("researchEnrollmentSessions"),
    frames: v.array(v.object({
      objectKey: v.string(),
      contentType: v.string(),
      poseBucket: v.optional(v.string()),
      timestampMs: v.optional(v.number()),
      guidance: v.optional(frameGuidanceMetadata),
    })),
  },
  handler: async (ctx, args) => {
    const session = await ctx.db.get(args.sessionId);
    if (!session) throw new Error("Research enrollment session not found");
    if (session.status !== "created" && session.status !== "uploading") {
      throw new Error(`Research session cannot accept uploads (status=${session.status})`);
    }
    if (
      !Number.isInteger(session.targetCount)
      || args.frames.length !== session.targetCount
      || args.frames.length > MAX_RESEARCH_FRAMES
    ) {
      throw new Error("Research frame count does not match the session target");
    }
    const now = Date.now();
    for (const frame of args.frames) {
      const existing = await ctx.db
        .query("researchEnrollmentFrames")
        .withIndex("by_object_key", (q) => q.eq("objectKey", frame.objectKey))
        .unique();
      if (existing) {
        if (existing.sessionId !== args.sessionId) throw new Error("Research object key already belongs to another session");
        await ctx.db.patch(existing._id, {
          contentType: frame.contentType,
          ...optionalFrameFields(frame),
          uploaded: false,
          verifiedAt: undefined,
          verificationError: undefined,
        });
      } else {
        await ctx.db.insert("researchEnrollmentFrames", {
          sessionId: args.sessionId,
          objectKey: frame.objectKey,
          contentType: frame.contentType,
          ...optionalFrameFields(frame),
          uploaded: false,
          createdAt: now,
        });
      }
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
  args: { sessionId: v.id("researchEnrollmentSessions") },
  handler: async (ctx, args) => {
    const frames = await ctx.db
      .query("researchEnrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    return {
      frames: frames.filter((frame) => frame.uploaded).map((frame) => ({
        objectKey: frame.objectKey,
        expectedSha256: frame.sha256,
        expectedSizeBytes: frame.sizeBytes,
      })),
    };
  },
});

export const recordSourceMediaVerification = internalMutation({
  args: {
    sessionId: v.id("researchEnrollmentSessions"),
    manifestHash: v.optional(v.string()),
    results: v.array(v.object({
      objectKey: v.string(),
      status: v.union(v.literal("verified"), v.literal("missing"), v.literal("corrupt")),
      sha256: v.optional(v.string()),
      sizeBytes: v.optional(v.number()),
      error: v.optional(v.string()),
    })),
  },
  handler: async (ctx, args) => {
    const now = Date.now();
    const frames = await ctx.db
      .query("researchEnrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    const byKey = new Map(args.results.map((result) => [result.objectKey, result]));
    let verifiedCount = 0;
    let missingCount = 0;
    let corruptCount = 0;
    for (const frame of frames) {
      const result = byKey.get(frame.objectKey);
      if (!result || result.status === "missing") {
        missingCount += 1;
        await ctx.db.patch(frame._id, {
          verifiedAt: now,
          verificationError: result?.error ?? "verification_missing_result",
        });
      } else if (result.status === "corrupt") {
        corruptCount += 1;
        await ctx.db.patch(frame._id, {
          verifiedAt: now,
          verifiedSizeBytes: result.sizeBytes,
          verificationError: result.error ?? "corrupt",
        });
      } else {
        verifiedCount += 1;
        await ctx.db.patch(frame._id, {
          sha256: result.sha256 ?? frame.sha256,
          verifiedSizeBytes: result.sizeBytes,
          verifiedAt: now,
          verificationError: undefined,
        });
      }
    }
    const expectedCount = frames.length;
    const state = expectedCount > 0 && verifiedCount === expectedCount
      ? "verified"
      : missingCount > 0
        ? "missing"
        : "corrupt";
    await ctx.db.patch(args.sessionId, {
      sourceMediaState: state,
      sourceMediaExpectedCount: expectedCount,
      sourceMediaVerifiedCount: verifiedCount,
      sourceMediaManifestHash: state === "verified" ? args.manifestHash : undefined,
      sourceMediaLastAuditAt: now,
      sourceMediaLastError: state === "verified" ? undefined : `missing=${missingCount}, corrupt=${corruptCount}`,
      sourceMediaUpdatedAt: now,
      updatedAt: now,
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
    sessionId: v.id("researchEnrollmentSessions"),
    workerToken: v.string(),
    frames: v.array(v.object({
      contentType: v.string(),
      poseBucket: v.optional(v.string()),
      timestampMs: v.optional(v.number()),
      guidance: v.optional(frameGuidanceMetadata),
    })),
  },
  handler: async (ctx, args): Promise<UploadPlan> => {
    requireWorkerToken(args.workerToken);
    if (!args.frames.length) throw new Error("At least one research frame is required");
    if (args.frames.length > MAX_RESEARCH_FRAMES) {
      throw new Error(`Research enrollment is limited to ${MAX_RESEARCH_FRAMES} curated frames`);
    }
    const records = args.frames.map((frame, index) => ({
      objectKey: `research-enrollment/${args.sessionId}/${String(index).padStart(3, "0")}.jpg`,
      contentType: frame.contentType,
      ...optionalFrameFields(frame),
    }));
    await ctx.runMutation(internal.researchR2.reserveFrames, { sessionId: args.sessionId, frames: records });
    return await ctx.runAction(internal.r2Node.createFrameUploadUrls, {
      frames: records.map((frame) => ({ objectKey: frame.objectKey, contentType: frame.contentType })),
    }) as UploadPlan;
  },
});

export const createFrameDownloadUrls = action({
  args: {
    sessionId: v.id("researchEnrollmentSessions"),
    objectKeys: v.array(v.string()),
    workerToken: v.string(),
  },
  handler: async (ctx, args): Promise<DownloadPlan> => {
    requireWorkerToken(args.workerToken);
    const prefix = `research-enrollment/${args.sessionId}/`;
    if (
      !args.objectKeys.length
      || args.objectKeys.length > MAX_RESEARCH_FRAMES
      || args.objectKeys.some((key) => !key.startsWith(prefix))
    ) {
      throw new Error("Research frame object keys do not belong to the session");
    }
    return await ctx.runAction(internal.r2Node.createFrameDownloadUrls, { objectKeys: args.objectKeys }) as DownloadPlan;
  },
});

export const verifySourceMediaForWorker = action({
  args: { sessionId: v.id("researchEnrollmentSessions"), workerToken: v.string() },
  handler: async (ctx, args): Promise<VerificationResponse> => {
    requireWorkerToken(args.workerToken);
    const manifest: { frames: Array<{ objectKey: string; expectedSha256?: string; expectedSizeBytes?: number }> } = await ctx.runQuery(
      internal.researchR2.frameManifestForVerification,
      { sessionId: args.sessionId },
    );
    if (!manifest.frames.length) throw new Error("Research session has no uploaded source frames");
    const verification: { results: VerificationResult[] } = await ctx.runAction(internal.r2Node.verifyFrameObjects, {
      frames: manifest.frames,
    });
    const sorted = [...verification.results].sort((a, b) => a.objectKey.localeCompare(b.objectKey));
    const manifestHash: string | undefined = sorted.every((item) => item.status === "verified")
      ? await ctx.runAction(internal.r2Node.hashVerificationManifest, { results: sorted }) as string
      : undefined;
    const summary = await ctx.runMutation(internal.researchR2.recordSourceMediaVerification, {
      sessionId: args.sessionId,
      manifestHash,
      results: verification.results,
    }) as VerificationSummary;
    return { ...summary, results: verification.results };
  },
});
