"use node";

import { createHash } from "node:crypto";
import { DeleteObjectCommand, GetObjectCommand, PutObjectCommand, S3Client } from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import { v } from "convex/values";
import { internalAction } from "./_generated/server";

function requireEnv(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`Missing Convex env var ${name}`);
  return value;
}

function presignExpiresIn(): number {
  const expiresIn = Number(process.env.R2_PRESIGN_EXPIRES_SECONDS ?? "300");
  if (!Number.isFinite(expiresIn) || expiresIn <= 0) {
    throw new Error("R2_PRESIGN_EXPIRES_SECONDS must be a positive number");
  }
  return expiresIn;
}

function r2Client() {
  const accountId = requireEnv("R2_ACCOUNT_ID");
  return new S3Client({
    region: "auto",
    endpoint: `https://${accountId}.r2.cloudflarestorage.com`,
    credentials: {
      accessKeyId: requireEnv("R2_ACCESS_KEY_ID"),
      secretAccessKey: requireEnv("R2_SECRET_ACCESS_KEY"),
    },
  });
}

export const createFrameUploadUrls = internalAction({
  args: {
    frames: v.array(v.object({
      objectKey: v.string(),
      contentType: v.string(),
    })),
  },
  handler: async (_ctx, args) => {
    const bucket = requireEnv("R2_BUCKET");
    const expiresIn = presignExpiresIn();
    const client = r2Client();
    const uploads = await Promise.all(args.frames.map(async (frame) => {
      const command = new PutObjectCommand({
        Bucket: bucket,
        Key: frame.objectKey,
        ContentType: frame.contentType,
      });
      return {
        objectKey: frame.objectKey,
        url: await getSignedUrl(client, command, { expiresIn }),
        contentType: frame.contentType,
        expiresIn,
      };
    }));
    return { uploads };
  },
});

export const createFrameDownloadUrls = internalAction({
  args: {
    objectKeys: v.array(v.string()),
  },
  handler: async (_ctx, args) => {
    const bucket = requireEnv("R2_BUCKET");
    const expiresIn = presignExpiresIn();
    const client = r2Client();
    const downloads = await Promise.all(args.objectKeys.map(async (objectKey) => {
      const command = new GetObjectCommand({
        Bucket: bucket,
        Key: objectKey,
      });
      return {
        objectKey,
        url: await getSignedUrl(client, command, { expiresIn }),
        expiresIn,
      };
    }));
    return { downloads };
  },
});

export const deleteFrameObjects = internalAction({
  args: { objectKeys: v.array(v.string()) },
  handler: async (_ctx, args) => {
    const bucket = requireEnv("R2_BUCKET");
    const client = r2Client();
    await Promise.all(args.objectKeys.map((objectKey) => client.send(new DeleteObjectCommand({
      Bucket: bucket,
      Key: objectKey,
    }))));
  },
});

type VerificationInput = {
  objectKey: string;
  expectedSha256?: string;
  expectedSizeBytes?: number;
};

/**
 * Read the object bytes from R2 and verify the immutable enrollment manifest.
 * A HEAD request is not enough here: it cannot detect a stale or incorrect
 * object body.  The action returns only hashes, sizes, and bounded status
 * labels; it never returns or logs image bytes.
 */
export const verifyFrameObjects = internalAction({
  args: {
    frames: v.array(v.object({
      objectKey: v.string(),
      expectedSha256: v.optional(v.string()),
      expectedSizeBytes: v.optional(v.number()),
    })),
  },
  handler: async (_ctx, args) => {
    const bucket = requireEnv("R2_BUCKET");
    const client = r2Client();
    const results = [] as Array<{
      objectKey: string;
      status: "verified" | "missing" | "corrupt";
      sha256?: string;
      sizeBytes?: number;
      error?: string;
    }>;

    for (const frame of args.frames) {
      try {
        const response = await client.send(new GetObjectCommand({
          Bucket: bucket,
          Key: frame.objectKey,
        }));
        if (!response.Body) {
          results.push({ objectKey: frame.objectKey, status: "missing", error: "empty_body" });
          continue;
        }
        const hash = createHash("sha256");
        let sizeBytes = 0;
        for await (const chunk of response.Body as AsyncIterable<Uint8Array>) {
          sizeBytes += chunk.byteLength;
          hash.update(chunk);
        }
        const sha256 = hash.digest("hex");
        const hasCompleteManifest = frame.expectedSizeBytes !== undefined && frame.expectedSha256 !== undefined;
        const sizeMatches = hasCompleteManifest && frame.expectedSizeBytes === sizeBytes;
        const hashMatches = hasCompleteManifest && frame.expectedSha256?.toLowerCase() === sha256;
        results.push({
          objectKey: frame.objectKey,
          status: hasCompleteManifest && sizeMatches && hashMatches ? "verified" : "corrupt",
          sha256,
          sizeBytes,
          error: hasCompleteManifest
            ? (sizeMatches && hashMatches ? undefined : "manifest_mismatch")
            : "missing_upload_manifest",
        });
      } catch (error) {
        const statusCode = (error as { $metadata?: { httpStatusCode?: number } }).$metadata?.httpStatusCode;
        const name = String((error as { name?: string }).name ?? "");
        results.push({
          objectKey: frame.objectKey,
          status: statusCode === 404 || name === "NoSuchKey" ? "missing" : "corrupt",
          error: statusCode === 404 || name === "NoSuchKey" ? "not_found" : "read_failed",
        });
      }
    }

    return { results };
  },
});

export const hashVerificationManifest = internalAction({
  args: {
    results: v.array(v.object({
      objectKey: v.string(),
      status: v.union(v.literal("verified"), v.literal("missing"), v.literal("corrupt")),
      sha256: v.optional(v.string()),
      sizeBytes: v.optional(v.number()),
      error: v.optional(v.string()),
    })),
  },
  handler: async (_ctx, args) => {
    const hash = createHash("sha256");
    hash.update(JSON.stringify(args.results));
    return hash.digest("hex");
  },
});
