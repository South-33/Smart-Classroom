import { defineSchema, defineTable } from "convex/server";
import { v } from "convex/values";

export const sessionStatus = v.union(
  v.literal("created"),
  v.literal("uploading"),
  v.literal("uploaded"),
  v.literal("processing"),
  v.literal("completed"),
  v.literal("failed"),
  v.literal("canceled")
);

export const frameGuidanceMetadata = v.object({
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

export default defineSchema({
  enrollmentSessions: defineTable({
    studentId: v.string(),
    status: sessionStatus,
    sourceName: v.optional(v.string()),
    deviceLabel: v.optional(v.string()),
    frameCount: v.number(),
    acceptedCount: v.number(),
    targetCount: v.number(),
    savedEmbeddingCount: v.number(),
    templateEmbeddingCount: v.number(),
    qualityScore: v.optional(v.number()),
    latestRejectionReason: v.optional(v.string()),
    error: v.optional(v.string()),
    createdAt: v.number(),
    updatedAt: v.number(),
    uploadedAt: v.optional(v.number()),
    processingStartedAt: v.optional(v.number()),
    completedAt: v.optional(v.number()),
    sourceMediaState: v.optional(v.union(v.literal("pending"), v.literal("retained"), v.literal("purged"))),
    sourceMediaUpdatedAt: v.optional(v.number()),
  }).index("by_status", ["status"]).index("by_student", ["studentId"]),

  enrollmentFrames: defineTable({
    sessionId: v.id("enrollmentSessions"),
    objectKey: v.string(),
    contentType: v.string(),
    sizeBytes: v.optional(v.number()),
    poseBucket: v.optional(v.string()),
    timestampMs: v.optional(v.number()),
    guidance: v.optional(frameGuidanceMetadata),
    uploaded: v.boolean(),
    createdAt: v.number(),
    uploadedAt: v.optional(v.number()),
  }).index("by_session", ["sessionId"]).index("by_object_key", ["objectKey"]),

  enrollmentIdentities: defineTable({
    embeddingBackend: v.string(),
    label: v.string(),
    embeddings: v.array(v.array(v.number())),
    embeddingKeys: v.array(v.string()),
    contentHash: v.string(),
    revision: v.number(),
    updatedAt: v.number(),
  })
    .index("by_backend", ["embeddingBackend"])
    .index("by_backend_label", ["embeddingBackend", "label"]),

  enrollmentIdentityDeletions: defineTable({
    embeddingBackend: v.string(),
    label: v.string(),
    deletedAt: v.number(),
  })
    .index("by_backend", ["embeddingBackend"])
    .index("by_backend_label", ["embeddingBackend", "label"]),
});
