"use node";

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
