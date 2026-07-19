import { ConvexError, v } from "convex/values";
import { mutation, query } from "./_generated/server";

const MAX_EMBEDDINGS_PER_IDENTITY = 64;
const MAX_EMBEDDING_DIMENSION = 2048;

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

function validateIdentity(
  embeddingBackend: string,
  label: string,
  embeddings: number[][],
  embeddingKeys: string[],
) {
  if (!embeddingBackend.trim() || !label.trim()) throw new ConvexError("Backend and label are required");
  if (embeddings.length < 1 || embeddings.length > MAX_EMBEDDINGS_PER_IDENTITY) {
    throw new ConvexError(`Identity must contain 1-${MAX_EMBEDDINGS_PER_IDENTITY} embeddings`);
  }
  if (embeddingKeys.length !== embeddings.length || new Set(embeddingKeys).size !== embeddingKeys.length) {
    throw new ConvexError("Embedding keys must be unique and aligned with embeddings");
  }
  const dimension = embeddings[0]?.length ?? 0;
  if (dimension < 1 || dimension > MAX_EMBEDDING_DIMENSION) throw new ConvexError("Invalid embedding dimension");
  if (embeddings.some((embedding) => embedding.length !== dimension || embedding.some((value) => !Number.isFinite(value)))) {
    throw new ConvexError("Embeddings must be finite and have one consistent dimension");
  }
}

export const listBackendsForWorker = query({
  args: { workerToken: v.string() },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const identities = await ctx.db.query("enrollmentIdentities").collect();
    return [...new Set(identities.map((identity) => identity.embeddingBackend))].sort();
  },
});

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

export const listDeletionsForWorker = query({
  args: { workerToken: v.string() },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    return await ctx.db.query("enrollmentIdentityDeletions").collect();
  },
});

export const mergeForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    embeddings: v.array(v.array(v.number())),
    embeddingKeys: v.array(v.string()),
    contentHash: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    const label = args.label.trim();
    validateIdentity(embeddingBackend, label, args.embeddings, args.embeddingKeys);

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
        embeddings: args.embeddings,
        embeddingKeys: args.embeddingKeys,
        contentHash: contentHash(args.embeddingKeys),
        revision: 1,
        updatedAt: Date.now(),
      });
      return await ctx.db.get(id);
    }

    const merged = new Map(existing.embeddingKeys.map((key, index) => [key, existing.embeddings[index]]));
    args.embeddingKeys.forEach((key, index) => merged.set(key, args.embeddings[index]));
    const entries = [...merged.entries()].slice(-MAX_EMBEDDINGS_PER_IDENTITY);
    const embeddingKeys = entries.map(([key]) => key);
    const embeddings = entries.map(([, embedding]) => embedding);
    const unchanged = embeddingKeys.length === existing.embeddingKeys.length
      && embeddingKeys.every((key, index) => key === existing.embeddingKeys[index]);
    if (unchanged) return existing;

    await ctx.db.patch(existing._id, {
      embeddings,
      embeddingKeys,
      contentHash: contentHash(embeddingKeys),
      revision: existing.revision + 1,
      updatedAt: Date.now(),
    });
    return await ctx.db.get(existing._id);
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

export const clearBackendForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    labels: v.array(v.string()),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const embeddingBackend = args.embeddingBackend.trim();
    if (!embeddingBackend) throw new Error("Backend is required");
    const identities = await ctx.db
      .query("enrollmentIdentities")
      .withIndex("by_backend", (q) => q.eq("embeddingBackend", embeddingBackend))
      .collect();
    const now = Date.now();
    const labels = new Set(args.labels.map((label) => label.trim()).filter(Boolean));
    for (const identity of identities) {
      await ctx.db.delete(identity._id);
      labels.add(identity.label);
    }
    for (const label of labels) {
      const deletion = await ctx.db
        .query("enrollmentIdentityDeletions")
        .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", embeddingBackend).eq("label", label))
        .unique();
      if (deletion) await ctx.db.patch(deletion._id, { deletedAt: now });
      else await ctx.db.insert("enrollmentIdentityDeletions", { embeddingBackend, label, deletedAt: now });
    }
    return { deleted: identities.length, tombstoned: labels.size };
  },
});

export const reviveForWorker = mutation({
  args: {
    embeddingBackend: v.string(),
    label: v.string(),
    workerToken: v.string(),
  },
  handler: async (ctx, args) => {
    requireWorkerToken(args.workerToken);
    const deletion = await ctx.db
      .query("enrollmentIdentityDeletions")
      .withIndex("by_backend_label", (q) => q.eq("embeddingBackend", args.embeddingBackend.trim()).eq("label", args.label.trim()))
      .unique();
    if (deletion) await ctx.db.delete(deletion._id);
    return { revived: Boolean(deletion) };
  },
});
