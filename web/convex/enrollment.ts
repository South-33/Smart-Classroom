import { v } from "convex/values";
import { mutation, query } from "./_generated/server";
import { sessionStatus } from "./schema";

export const createSession = mutation({
  args: {
    studentId: v.string(),
    sourceName: v.optional(v.string()),
    deviceLabel: v.optional(v.string()),
    targetCount: v.optional(v.number()),
  },
  handler: async (ctx, args) => {
    const now = Date.now();
    return await ctx.db.insert("enrollmentSessions", {
      studentId: args.studentId.trim(),
      status: "created",
      sourceName: args.sourceName,
      deviceLabel: args.deviceLabel,
      frameCount: 0,
      acceptedCount: 0,
      targetCount: args.targetCount ?? 8,
      savedEmbeddingCount: 0,
      templateEmbeddingCount: 0,
      createdAt: now,
      updatedAt: now,
    });
  },
});

export const listSessions = query({
  args: { limit: v.optional(v.number()) },
  handler: async (ctx, args) => {
    const sessions = await ctx.db.query("enrollmentSessions").order("desc").take(args.limit ?? 30);
    return sessions;
  },
});

export const getSession = query({
  args: { sessionId: v.id("enrollmentSessions") },
  handler: async (ctx, args) => {
    const session = await ctx.db.get(args.sessionId);
    if (!session) return null;
    const frames = await ctx.db
      .query("enrollmentFrames")
      .withIndex("by_session", (q) => q.eq("sessionId", args.sessionId))
      .collect();
    return { ...session, frames };
  },
});

export const markFramesUploaded = mutation({
  args: {
    sessionId: v.id("enrollmentSessions"),
    frames: v.array(v.object({
      objectKey: v.string(),
      sizeBytes: v.optional(v.number()),
    })),
  },
  handler: async (ctx, args) => {
    const now = Date.now();
    for (const frame of args.frames) {
      const existing = await ctx.db
        .query("enrollmentFrames")
        .withIndex("by_object_key", (q) => q.eq("objectKey", frame.objectKey))
        .unique();
      if (existing) {
        await ctx.db.patch(existing._id, {
          uploaded: true,
          uploadedAt: now,
          sizeBytes: frame.sizeBytes,
        });
      }
    }
    await ctx.db.patch(args.sessionId, {
      status: "uploaded",
      uploadedAt: now,
      updatedAt: now,
      frameCount: args.frames.length,
      acceptedCount: args.frames.length,
    });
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
    workerToken: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    const expectedToken = process.env.MODEL_WORKER_TOKEN;
    if (expectedToken && args.workerToken !== expectedToken) {
      throw new Error("Invalid worker token");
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
    if (args.status === "processing") patch.processingStartedAt = now;
    if (["completed", "failed", "canceled"].includes(args.status)) patch.completedAt = now;
    await ctx.db.patch(args.sessionId, patch);
  },
});
