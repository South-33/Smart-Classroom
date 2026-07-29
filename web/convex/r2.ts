import { v } from "convex/values";
import { action, internalMutation, internalQuery } from "./_generated/server";
import { internal } from "./_generated/api";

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
});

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
  }>;
};

type DownloadPlan = {
  downloads: Array<{
    objectKey: string;
    url: string;
    expiresIn: number;
  }>;
};

function optionalFrameFields(frame: OptionalFrameFields): OptionalFrameFields {
  const fields: OptionalFrameFields = {};
  if (frame.poseBucket !== undefined) fields.poseBucket = frame.poseBucket;
  if (frame.timestampMs !== undefined) fields.timestampMs = frame.timestampMs;
  if (frame.guidance !== undefined) fields.guidance = frame.guidance;
  return fields;
}

export const reserveFrames = internalMutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    frames: v.array(v.object({
      objectKey: v.string(),
      contentType: v.string(),
      poseBucket: v.optional(v.string()),
      timestampMs: v.optional(v.number()),
      guidance: v.optional(frameGuidanceMetadata),
    })),
  },
  handler: async (ctx, args): Promise<void> => {
    const now = Date.now();
    for (const frame of args.frames) {
      await ctx.db.insert("enrollmentFrames", {
        sessionId: args.sessionId,
        objectKey: frame.objectKey,
        contentType: frame.contentType,
        ...optionalFrameFields(frame),
        uploaded: false,
        createdAt: now,
      });
    }
    await ctx.db.patch(args.sessionId, {
      status: "uploading",
      frameCount: args.frames.length,
      updatedAt: now,
    });
  },
});

export const uploadedFrameKeys = internalQuery({
  args: { sessionId: v.id("enrollmentSessions") },
  handler: async (ctx, args) => {
    const frames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    return frames.filter((frame) => frame.uploaded).map((frame) => frame.objectKey);
  },
});

export const markSourceMediaPurged = internalMutation({
  args: { sessionId: v.id("enrollmentSessions") },
  handler: async (ctx, args) => {
    await ctx.db.patch(args.sessionId, {
      sourceMediaState: "purged",
      sourceMediaUpdatedAt: Date.now(),
    });
  },
});

export const createFrameUploadUrls = action({
  args: {
    sessionId: v.id("enrollmentSessions"),
    frames: v.array(v.object({
      contentType: v.string(),
      poseBucket: v.optional(v.string()),
      timestampMs: v.optional(v.number()),
      guidance: v.optional(frameGuidanceMetadata),
    })),
  },
  handler: async (ctx, args): Promise<UploadPlan> => {
    if (!args.frames.length) throw new Error("At least one frame is required");
    const frameRecords = args.frames.map((frame, index) => {
      const objectKey = `enrollment/${args.sessionId}/${String(index).padStart(3, "0")}.jpg`;
      return {
        objectKey,
        contentType: frame.contentType,
        ...optionalFrameFields(frame),
      };
    });

    await ctx.runMutation(internal.r2.reserveFrames, {
      sessionId: args.sessionId,
      frames: frameRecords,
    });

    return await ctx.runAction(internal.r2Node.createFrameUploadUrls, {
      frames: frameRecords.map((frame) => ({
        objectKey: frame.objectKey,
        contentType: frame.contentType,
      })),
    }) as UploadPlan;
  },
});

export const createFrameDownloadUrls = action({
  args: {
    sessionId: v.id("enrollmentSessions"),
    objectKeys: v.array(v.string()),
    workerToken: v.optional(v.string()),
  },
  handler: async (_ctx, args): Promise<DownloadPlan> => {
    const expectedToken = process.env.MODEL_WORKER_TOKEN;
    if (expectedToken && args.workerToken !== expectedToken) {
      throw new Error("Invalid worker token");
    }
    if (!args.objectKeys.length) throw new Error("At least one frame is required");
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

function sourceMediaRetention(): "retain" | "purge_after_embedding" {
  const policy = process.env.ENROLLMENT_SOURCE_RETENTION ?? "retain";
  if (policy === "retain" || policy === "purge_after_embedding") return policy;
  throw new Error("ENROLLMENT_SOURCE_RETENTION must be retain or purge_after_embedding");
}

export const finalizeSourceMediaForWorker = action({
  args: {
    sessionId: v.id("enrollmentSessions"),
    workerToken: v.optional(v.string()),
  },
  handler: async (ctx, args): Promise<{ retained: boolean; deleted: number }> => {
    const expectedToken = process.env.MODEL_WORKER_TOKEN;
    if (expectedToken && args.workerToken !== expectedToken) {
      throw new Error("Invalid worker token");
    }
    if (sourceMediaRetention() === "retain") return { retained: true, deleted: 0 };
    const objectKeys: string[] = await ctx.runQuery(
      internal.r2.uploadedFrameKeys,
      { sessionId: args.sessionId },
    );
    if (objectKeys.length) {
      await ctx.runAction(internal.r2Node.deleteFrameObjects, { objectKeys });
    }
    await ctx.runMutation(internal.r2.markSourceMediaPurged, { sessionId: args.sessionId });
    return { retained: false, deleted: objectKeys.length };
  },
});
