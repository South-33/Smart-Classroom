import { ConvexError, v } from "convex/values";
import { mutation, query } from "./_generated/server";
import { embeddingModelManifest, embeddingProvenance } from "./schema";

const MAX_EMBEDDINGS_PER_IDENTITY = 64;
const MAX_EMBEDDING_DIMENSION = 2048;
const MAX_IDENTITY_LABEL_LENGTH = 128;
const MAX_EMBEDDING_KEY_LENGTH = 256;
const identityRole = v.union(
  v.literal("student"),
  v.literal("teacher"),
  v.literal("staff"),
  v.literal("admin"),
  v.literal("cleaner"),
);

function requireWorkerToken(token: string | undefined) {
  const expectedToken = process.env.MODEL_WORKER_TOKEN;
  if (!expectedToken) {
    throw new ConvexError("MODEL_WORKER_TOKEN is not configured for identity sync");
  }
  if (token !== expectedToken) {
    throw new ConvexError("Invalid worker token");
  }
}

function contentHash(keys: string[]) {
  let hash = 2166136261;
  for (const character of keys.join("\n")) {
    hash ^= character.charCodeAt(0);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

function modelManifestContract(manifest: any): any {
  if (!manifest) return null;
  const { sourceMediaManifestHash: _sourceMediaManifestHash, ...contract } = manifest;
  return contract;
}

function validateIdentity(
  embeddingBackend: string,
  label: string,
  embeddings: number[][],
  embeddingKeys: string[],
  modelManifest?: {
    backendNamespace: string;
    checkpointName?: string;
    checkpointSha256?: string;
    embeddingDimension: number;
    inputColorSpace: string;
    preprocessingVersion: string;
    alignmentVersion: string;
    enrollmentPipelineVersion: string;
    sourceMediaManifestHash?: string;
  },
  provenance?: Array<{
    embeddingKey: string;
    role: "sample" | "derived_centroid";
    sourceMediaManifestHash?: string;
  }>,
) {
  if (!embeddingBackend.trim() || !label.trim()) throw new ConvexError("Backend and label are required");
  if (embeddingBackend.length > MAX_IDENTITY_LABEL_LENGTH || label.length > MAX_IDENTITY_LABEL_LENGTH) {
    throw new ConvexError(`Backend and labels must be at most ${MAX_IDENTITY_LABEL_LENGTH} characters`);
  }
  if (embeddings.length < 1 || embeddings.length > MAX_EMBEDDINGS_PER_IDENTITY) {
    throw new ConvexError(`Identity must contain 1-${MAX_EMBEDDINGS_PER_IDENTITY} embeddings`);
  }
  if (embeddingKeys.length !== embeddings.length
    || new Set(embeddingKeys).size !== embeddingKeys.length
    || embeddingKeys.some((key) => key.length > MAX_EMBEDDING_KEY_LENGTH)) {
    throw new ConvexError("Embedding keys must be unique and aligned with embeddings");
  }
  const dimension = embeddings[0]?.length ?? 0;
  if (dimension < 1 || dimension > MAX_EMBEDDING_DIMENSION) throw new ConvexError("Invalid embedding dimension");
  if (embeddings.some((embedding) => embedding.length !== dimension || embedding.some((value) => !Number.isFinite(value)))) {
    throw new ConvexError("Embeddings must be finite and have one consistent dimension");
  }
  if (modelManifest) {
    if (modelManifest.backendNamespace !== embeddingBackend) {
      throw new ConvexError("Model manifest namespace does not match embedding backend");
    }
    if (modelManifest.embeddingDimension !== dimension) {
      throw new ConvexError("Model manifest dimension does not match embeddings");
    }
    if (!modelManifest.inputColorSpace.trim()
      || !modelManifest.preprocessingVersion.trim()
      || !modelManifest.alignmentVersion.trim()
      || !modelManifest.enrollmentPipelineVersion.trim()) {
      throw new ConvexError("Model manifest is incomplete");
    }
    if (!modelManifest.checkpointName?.trim()
      || !/^[a-f0-9]{64}$/i.test(modelManifest.checkpointSha256 ?? "")) {
      throw new ConvexError("Model manifest must include a checkpoint name and SHA-256");
    }
    if (modelManifest.sourceMediaManifestHash !== undefined
      && !/^[a-f0-9]{64}$/i.test(modelManifest.sourceMediaManifestHash)) {
      throw new ConvexError("Source-media manifest hash is invalid");
    }
  }
  if (provenance !== undefined) {
    if (provenance.length !== embeddings.length) {
      throw new ConvexError("Embedding provenance must align with embeddings");
    }
    if (provenance.some((entry, index) => entry.embeddingKey !== embeddingKeys[index])) {
      throw new ConvexError("Embedding provenance keys must align with embeddings");
    }
  }
}

function requireSourceBackedEnrollment(
  modelManifest: any,
  provenance: any[] | undefined,
) {
  const sourceManifestHash = modelManifest?.sourceMediaManifestHash;
  if (!sourceManifestHash) {
    throw new ConvexError("Enrollment replacement requires verified source-media provenance");
  }
  if (!provenance?.length) {
    throw new ConvexError("Enrollment replacement requires embedding provenance");
  }
  for (const entry of provenance) {
    if (entry.sourceMediaManifestHash !== sourceManifestHash || !entry.sourceSessionId?.trim()) {
      throw new ConvexError("Enrollment provenance does not match its source-media manifest");
    }
    if (entry.role === "sample"
      && (!entry.sourceObjectKey?.trim() || !/^[a-f0-9]{64}$/i.test(entry.sourceSha256 ?? ""))) {
      throw new ConvexError("Enrollment samples must retain their source object and SHA-256");
    }
  }
}

export const listForWorker = query({
  args: {
    embeddingBackend: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    return await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend", (q) => q.eq("embeddingBackend", args.embeddingBackend))
      .collect();
  },
});

/**
 * The Jetson worker needs a consistent identity/deletion snapshot. Keeping
 * these reads in one query avoids a separate Convex invocation for each
 * backend and prevents the worker from comparing data from different points
 * in time.
 */
export const snapshotForWorker = query({
  args: { workerToken: v.string() },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const identities = await ctx.db.query("enrollmentIdentities").collect();
    const deletions = await ctx.db.query("enrollmentIdentityDeletions").collect();
    return { identities, deletions };
  },
});

export const mergeForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    embeddings: v.array(v.array(v.number())),
    embeddingKeys: v.array(v.string()),
    contentHash: v.string(),
    modelManifest: v.optional(embeddingModelManifest),
    embeddingProvenance: v.optional(v.array(embeddingProvenance)),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const label = args.label.trim();
    validateIdentity(
      embeddingBackend,
      label,
      args.embeddings,
      args.embeddingKeys,
      args.modelManifest,
      args.embeddingProvenance,
    );

    const deletion = await ctx.db
      .query("enrollmentIdentityDeletions")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (deletion) return null;

    const existing = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (!existing) {
      const id = await ctx.db.insert("enrollmentIdentities", {
        embeddingBackend,
        label,
        enabled: true,
        embeddings: args.embeddings,
        embeddingKeys: args.embeddingKeys,
        contentHash: contentHash(args.embeddingKeys),
        revision: 1,
        updatedAt: Date.now(),
        modelManifest: args.modelManifest,
        embeddingProvenance: args.embeddingProvenance,
      });
      return await ctx.db.get(id);
    }

    const mergedModelManifest = args.modelManifest
      ? { ...(existing.modelManifest ?? {}), ...args.modelManifest }
      : existing.modelManifest;
    if (existing.modelManifest && args.modelManifest
      && JSON.stringify(modelManifestContract(existing.modelManifest))
        !== JSON.stringify(modelManifestContract(args.modelManifest))) {
      throw new ConvexError("Embedding model manifest changed inside one backend namespace");
    }
    const existingProvenance = existing.embeddingProvenance ?? [];
    const incomingProvenance = args.embeddingProvenance ?? [];
    const merged = new Map(existing.embeddingKeys.map((key, index) => [
      key,
      {
        embedding: existing.embeddings[index],
        provenance: existingProvenance[index],
      },
    ]));
    args.embeddingKeys.forEach((key, index) => merged.set(key, {
      embedding: args.embeddings[index],
      provenance: incomingProvenance[index],
    }));
    const entries = [...merged.entries()].slice(-MAX_EMBEDDINGS_PER_IDENTITY);
    const embeddingKeys = entries.map(([key]) => key);
    const embeddings = entries.map(([, value]) => value.embedding);
    const mergedProvenance = entries.some(([, value]) => value.provenance !== undefined)
      ? entries.map(([key, value]) => value.provenance ?? { embeddingKey: key, role: "sample" as const })
      : undefined;
    const unchanged = embeddingKeys.length === existing.embeddingKeys.length
      && embeddingKeys.every((key, index) => key === existing.embeddingKeys[index]);
    const manifestUnchanged = JSON.stringify(modelManifestContract(existing.modelManifest))
      === JSON.stringify(modelManifestContract(mergedModelManifest));
    const provenanceUnchanged = JSON.stringify(existing.embeddingProvenance ?? null)
      === JSON.stringify(mergedProvenance ?? null);
    if (unchanged && manifestUnchanged && provenanceUnchanged) return existing;

    await ctx.db.patch(existing._id, {
      embeddings,
      embeddingKeys,
      contentHash: contentHash(embeddingKeys),
      revision: existing.revision + 1,
      updatedAt: Date.now(),
      modelManifest: mergedModelManifest,
      embeddingProvenance: mergedProvenance,
    });
    return await ctx.db.get(existing._id);
  },
});

/**
 * Publish one verified full enrollment as the canonical identity snapshot.
 * Unlike mergeForWorker, this intentionally never carries vectors forward
 * from an earlier enrollment session or legacy record.
 */
export const replaceForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    embeddings: v.array(v.array(v.number())),
    embeddingKeys: v.array(v.string()),
    contentHash: v.string(),
    modelManifest: v.optional(embeddingModelManifest),
    embeddingProvenance: v.optional(v.array(embeddingProvenance)),
    sessionCompletion: v.optional(v.object({
      sessionId: v.id("enrollmentSessions"),
      processingClaimId: v.string(),
    })),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const label = args.label.trim();
    validateIdentity(
      embeddingBackend,
      label,
      args.embeddings,
      args.embeddingKeys,
      args.modelManifest,
      args.embeddingProvenance,
    );
    requireSourceBackedEnrollment(args.modelManifest, args.embeddingProvenance);

    const deletion = await ctx.db
      .query("enrollmentIdentityDeletions")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (deletion) await ctx.db.delete(deletion._id);

    const existing = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    const unchanged = existing
      && JSON.stringify(existing.embeddings) === JSON.stringify(args.embeddings)
      && JSON.stringify(existing.embeddingKeys) === JSON.stringify(args.embeddingKeys)
      && JSON.stringify(existing.modelManifest ?? null) === JSON.stringify(args.modelManifest ?? null)
      && JSON.stringify(existing.embeddingProvenance ?? null) === JSON.stringify(args.embeddingProvenance ?? null);
    if (args.sessionCompletion) {
      if (existing && !unchanged) throw new ConvexError("This name is already enrolled; choose a new name or use enrollment editing");
      const completion = args.sessionCompletion;
      const session = await ctx.db.get(completion.sessionId);
      if (!session || session.studentId !== label || session.sourceMediaState !== "verified"
        || session.sourceMediaManifestHash !== args.modelManifest?.sourceMediaManifestHash
        || args.embeddingProvenance?.some((source) => source.sourceSessionId !== completion.sessionId)) {
        throw new ConvexError("Named profile does not match its verified source session");
      }
      if (!(session.status === "completed" && unchanged)) {
        if (session.status !== "processing" || session.processingClaimId !== completion.processingClaimId) {
          throw new ConvexError("Enrollment processing claim does not own this session");
        }
        await ctx.db.patch(session._id, {
          status: "completed",
          acceptedCount: session.sourceMediaVerifiedCount ?? args.embeddings.length,
          savedEmbeddingCount: args.embeddings.length,
          templateEmbeddingCount: (args.embeddingProvenance ?? []).filter((source) => source.role === "derived_centroid").length,
          completedAt: Date.now(),
          updatedAt: Date.now(),
          processingClaimId: undefined,
        });
      }
    }
    if (unchanged) return existing;

    const now = Date.now();
    if (!existing) {
      const id = await ctx.db.insert("enrollmentIdentities", {
        embeddingBackend,
        label,
        enabled: true,
        embeddings: args.embeddings,
        embeddingKeys: args.embeddingKeys,
        contentHash: contentHash(args.embeddingKeys),
        revision: 1,
        updatedAt: now,
        modelManifest: args.modelManifest,
        embeddingProvenance: args.embeddingProvenance,
      });
      return await ctx.db.get(id);
    }

    await ctx.db.patch(existing._id, {
      embeddings: args.embeddings,
      embeddingKeys: args.embeddingKeys,
      contentHash: contentHash(args.embeddingKeys),
      revision: existing.revision + 1,
      updatedAt: now,
      modelManifest: args.modelManifest,
      embeddingProvenance: args.embeddingProvenance,
    });
    return await ctx.db.get(existing._id);
  },
});

/** Suspend or resume recognition without deleting enrollment data. */
export const setEnabledForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    enabled: v.boolean(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const label = args.label.trim();
    if (!embeddingBackend || !label) throw new ConvexError("Backend and label are required");
    const existing = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (!existing) throw new ConvexError(`Identity '${label}' was not found`);
    const current = existing.enabled !== false;
    if (current === args.enabled) return { changed: false, label, enabled: current };
    await ctx.db.patch(existing._id, {
      enabled: args.enabled,
      revision: existing.revision + 1,
      updatedAt: Date.now(),
    });
    return { changed: true, label, enabled: args.enabled };
  },
});

/** Keep door-access classification with the canonical enrolled identity. */
export const setRoleForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    role: identityRole,
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const label = args.label.trim();
    if (!embeddingBackend || !label) throw new ConvexError("Backend and label are required");
    const existing = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (!existing) throw new ConvexError(`Identity '${label}' was not found`);
    if (existing.role === args.role && existing.roles?.length === 1 && existing.roles[0] === args.role) {
      return { changed: false, label, role: args.role };
    }
    await ctx.db.patch(existing._id, {
      role: args.role,
      roles: [args.role],
      revision: existing.revision + 1,
      updatedAt: Date.now(),
    });
    return { changed: true, label, role: args.role };
  },
});

/** One identity can belong to attendance and access groups at the same time. */
export const setRolesForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    roles: v.array(identityRole),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const label = args.label.trim();
    if (!embeddingBackend || !label) throw new ConvexError("Backend and label are required");
    const roleOrder = ["student", "teacher", "staff", "admin", "cleaner"] as const;
    const requested = new Set(args.roles);
    const roles = roleOrder.filter((role) => requested.has(role));
    const existing = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (!existing) throw new ConvexError(`Identity '${label}' was not found`);
    const currentRoles = existing.roles ?? (existing.role ? [existing.role] : []);
    if (JSON.stringify(currentRoles) === JSON.stringify(roles)) {
      return { changed: false, label, roles };
    }
    await ctx.db.patch(existing._id, {
      roles,
      role: roles[0],
      revision: existing.revision + 1,
      updatedAt: Date.now(),
    });
    return { changed: true, label, roles };
  },
});

export const deleteForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const label = args.label.trim();
    const existing = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (existing) await ctx.db.delete(existing._id);

    const deletion = await ctx.db
      .query("enrollmentIdentityDeletions")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
      .unique();
    if (deletion) {
      await ctx.db.patch(deletion._id, { deletedAt: Date.now() });
    } else {
      await ctx.db.insert("enrollmentIdentityDeletions", { embeddingBackend, label, deletedAt: Date.now() });
    }
    return { deleted: Boolean(existing) };
  },
});

export const renameForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    oldLabel: v.string(),
    newLabel: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const oldLabel = args.oldLabel.trim();
    const newLabel = args.newLabel.trim();
    if (!embeddingBackend || !oldLabel || !newLabel) throw new Error("Backend and labels are required");
    if (oldLabel === newLabel) return { renamed: false, unchanged: true };

    const existing = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", oldLabel))
      .unique();
    if (!existing) throw new ConvexError(`Identity '${oldLabel}' was not found`);
    const collision = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", newLabel))
      .unique();
    if (collision) throw new ConvexError(`Identity '${newLabel}' already exists`);

    const oldDeletion = await ctx.db
      .query("enrollmentIdentityDeletions")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", oldLabel))
      .unique();
    if (oldDeletion) {
      await ctx.db.patch(oldDeletion._id, { deletedAt: Date.now() });
    } else {
      await ctx.db.insert("enrollmentIdentityDeletions", { embeddingBackend, label: oldLabel, deletedAt: Date.now() });
    }
    const newDeletion = await ctx.db
      .query("enrollmentIdentityDeletions")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", newLabel))
      .unique();
    if (newDeletion) await ctx.db.delete(newDeletion._id);
    await ctx.db.patch(existing._id, {
      label: newLabel,
      revision: existing.revision + 1,
      updatedAt: Date.now(),
    });
    return { renamed: true, oldLabel, newLabel };
  },
});
