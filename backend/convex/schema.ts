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

export const sourceMediaState = v.union(
  // The first three values are retained for backwards compatibility with
  // sessions created before source read-back verification was added.
  v.literal("pending"),
  v.literal("retained"),
  v.literal("purged"),
  v.literal("pending_verification"),
  v.literal("verified"),
  v.literal("missing"),
  v.literal("corrupt"),
  v.literal("repair_pending"),
  v.literal("unrecoverable"),
);

export const embeddingModelManifest = v.object({
  backendNamespace: v.string(),
  checkpointName: v.optional(v.string()),
  checkpointSha256: v.optional(v.string()),
  inputColorSpace: v.string(),
  preprocessingVersion: v.string(),
  alignmentVersion: v.string(),
  embeddingDimension: v.number(),
  enrollmentPipelineVersion: v.string(),
  sourceMediaManifestHash: v.optional(v.string()),
  buildId: v.optional(v.string()),
});

export const embeddingProvenance = v.object({
  embeddingKey: v.string(),
  role: v.union(v.literal("sample"), v.literal("derived_centroid")),
  sourceSessionId: v.optional(v.string()),
  sourceObjectKey: v.optional(v.string()),
  sourceSha256: v.optional(v.string()),
  sourceMediaManifestHash: v.optional(v.string()),
  sampleMetadata: v.optional(v.object({
    qualityScore: v.optional(v.number()),
    faceConfidence: v.optional(v.number()),
    faceSize: v.optional(v.number()),
    blurScore: v.optional(v.number()),
    brightnessScore: v.optional(v.number()),
    bucket: v.optional(v.string()),
    sourceFrameIndex: v.optional(v.number()),
    sourceTimestampMs: v.optional(v.number()),
    sourceTrackId: v.optional(v.number()),
  })),
});

export default defineSchema({
  pilotAccessGrants: defineTable({
    tokenHash: v.string(),
    expiresAt: v.number(),
    createdAt: v.number(),
    consumedAt: v.optional(v.number()),
    sessionId: v.optional(v.id("enrollmentSessions")),
  })
    .index("by_token_hash", ["tokenHash"])
    .index("by_expires_at", ["expiresAt"]),

  enrollmentSessions: defineTable({
    studentId: v.string(),
    // Optional because sessions created before browser capabilities remain in
    // the retained enrollment history. New hosted sessions always populate it.
    sessionTokenHash: v.optional(v.string()),
    sessionTokenExpiresAt: v.optional(v.number()),
    noticeVersion: v.optional(v.string()),
    noticeAcknowledgedAt: v.optional(v.number()),
    noticeAcknowledgedAtServer: v.optional(v.number()),
    authorizationReference: v.optional(v.string()),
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
    processingClaimId: v.optional(v.string()),
    completedAt: v.optional(v.number()),
    sourceMediaState: v.optional(sourceMediaState),
    sourceMediaUpdatedAt: v.optional(v.number()),
    sourceMediaExpectedCount: v.optional(v.number()),
    sourceMediaVerifiedCount: v.optional(v.number()),
    sourceMediaManifestHash: v.optional(v.string()),
    sourceMediaLastAuditAt: v.optional(v.number()),
    sourceMediaLastError: v.optional(v.string()),
  })
    .index("by_session_token_hash", ["sessionTokenHash"])
    .index("by_status", ["status"])
    .index("by_status_processing_started_at", ["status", "processingStartedAt"])
    .index("by_student", ["studentId"]),

  // Retained legacy storage only. The research enrollment execution path is
  // retired, but production still contains rows in these tables. Keep the
  // schema and indexes represented until those rows are migrated or removed
  // explicitly; a normal Convex deploy must not silently drop their indexes.
  researchEnrollmentSessions: defineTable({
    participantLabel: v.string(),
    status: sessionStatus,
    sourceName: v.optional(v.string()),
    deviceLabel: v.optional(v.string()),
    frameCount: v.number(),
    acceptedCount: v.number(),
    targetCount: v.number(),
    reportVersion: v.optional(v.string()),
    reportStrategyCount: v.optional(v.number()),
    embeddingBackend: v.optional(v.string()),
    qualityScore: v.optional(v.number()),
    latestRejectionReason: v.optional(v.string()),
    error: v.optional(v.string()),
    createdAt: v.number(),
    updatedAt: v.number(),
    uploadedAt: v.optional(v.number()),
    processingStartedAt: v.optional(v.number()),
    processingClaimId: v.optional(v.string()),
    completedAt: v.optional(v.number()),
    sourceMediaState: v.optional(sourceMediaState),
    sourceMediaUpdatedAt: v.optional(v.number()),
    sourceMediaExpectedCount: v.optional(v.number()),
    sourceMediaVerifiedCount: v.optional(v.number()),
    sourceMediaManifestHash: v.optional(v.string()),
    sourceMediaLastAuditAt: v.optional(v.number()),
    sourceMediaLastError: v.optional(v.string()),
  })
    .index("by_status", ["status"])
    .index("by_status_processing_started_at", ["status", "processingStartedAt"])
    .index("by_participant", ["participantLabel"]),

  researchEnrollmentFrames: defineTable({
    sessionId: v.id("researchEnrollmentSessions"),
    objectKey: v.string(),
    contentType: v.string(),
    sizeBytes: v.optional(v.number()),
    sha256: v.optional(v.string()),
    verifiedSizeBytes: v.optional(v.number()),
    verifiedAt: v.optional(v.number()),
    verificationError: v.optional(v.string()),
    poseBucket: v.optional(v.string()),
    timestampMs: v.optional(v.number()),
    guidance: v.optional(frameGuidanceMetadata),
    uploaded: v.boolean(),
    createdAt: v.number(),
    uploadedAt: v.optional(v.number()),
  }).index("by_session", ["sessionId"]).index("by_object_key", ["objectKey"]),

  researchEnrollmentBenchmarks: defineTable({
    sessionId: v.id("researchEnrollmentSessions"),
    reportVersion: v.string(),
    embeddingBackend: v.string(),
    reportJson: v.string(),
    frameCount: v.number(),
    strategyCount: v.number(),
    processingMs: v.number(),
    createdAt: v.number(),
  }).index("by_session", ["sessionId"]),

  enrollmentFrames: defineTable({
    sessionId: v.id("enrollmentSessions"),
    objectKey: v.string(),
    contentType: v.string(),
    processingObjectKey: v.optional(v.string()),
    processingContentType: v.optional(v.string()),
    processingVariant: v.optional(v.string()),
    processingSizeBytes: v.optional(v.number()),
    processingSha256: v.optional(v.string()),
    processingUploadedAt: v.optional(v.number()),
    sizeBytes: v.optional(v.number()),
    sha256: v.optional(v.string()),
    verifiedSizeBytes: v.optional(v.number()),
    verifiedAt: v.optional(v.number()),
    verificationError: v.optional(v.string()),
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
    enabled: v.optional(v.boolean()),
    role: v.optional(v.union(
      v.literal("student"),
      v.literal("teacher"),
      v.literal("staff"),
      v.literal("admin"),
      v.literal("cleaner"),
    )),
    roles: v.optional(v.array(v.union(
      v.literal("student"),
      v.literal("teacher"),
      v.literal("staff"),
      v.literal("admin"),
      v.literal("cleaner"),
    ))),
    embeddings: v.array(v.array(v.number())),
    embeddingKeys: v.array(v.string()),
    contentHash: v.string(),
    revision: v.number(),
    updatedAt: v.number(),
    modelManifest: v.optional(embeddingModelManifest),
    embeddingProvenance: v.optional(v.array(embeddingProvenance)),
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

  // Preserve historical migration evidence and audits. Their unused worker
  // maintenance APIs are retired; removing API code must not remove saved data.
  identityBackendReleaseEvidence: defineTable({
    retiringBackend: v.string(),
    replacementBackend: v.string(),
    labels: v.array(v.string()),
    sourceMediaManifestHashes: v.array(v.object({
      label: v.string(),
      hash: v.string(),
    })),
    replacementIdentities: v.array(v.object({
      label: v.string(),
      contentHash: v.string(),
    })),
    switchedAt: v.number(),
    coldStartSmokeAt: v.number(),
    rollbackVerifiedAt: v.number(),
    retentionUntil: v.number(),
    createdAt: v.number(),
  }).index("by_retiring_backend", ["retiringBackend"]),

  identityCleanupAudits: defineTable({
    action: v.literal("retire_backend"),
    embeddingBackend: v.string(),
    labels: v.array(v.string()),
    reason: v.string(),
    deletedCount: v.number(),
    releaseEvidenceId: v.optional(v.id("identityBackendReleaseEvidence")),
    createdAt: v.number(),
  }).index("by_backend", ["embeddingBackend"]),
});
