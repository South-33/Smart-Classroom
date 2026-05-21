import { GetObjectCommand, PutObjectCommand, S3Client } from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import { v } from "convex/values";
import { action, internalMutation } from "./_generated/server";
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

function optionalFrameFields(frame: OptionalFrameFields): OptionalFrameFields {
  const fields: OptionalFrameFields = {};
  if (frame.poseBucket !== undefined) fields.poseBucket = frame.poseBucket;
  if (frame.timestampMs !== undefined) fields.timestampMs = frame.timestampMs;
  if (frame.guidance !== undefined) fields.guidance = frame.guidance;
  return fields;
}

function requireEnv(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`Missing Convex env var ${name}`);
  return value;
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
  handler: async (ctx, args) => {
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
  handler: async (ctx, args) => {
    if (!args.frames.length) throw new Error("At least one frame is required");
    const bucket = requireEnv("R2_BUCKET");
    const expiresIn = Number(process.env.R2_PRESIGN_EXPIRES_SECONDS ?? "300");
    const client = r2Client();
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

    const uploads = await Promise.all(frameRecords.map(async (frame) => {
      const command = new PutObjectCommand({
        Bucket: bucket,
        Key: frame.objectKey,
        ContentType: frame.contentType,
      });
      const url = await getSignedUrl(client, command, { expiresIn });
      return {
        objectKey: frame.objectKey,
        url,
        contentType: frame.contentType,
        expiresIn,
      };
    }));

    return { uploads };
  },
});

export const createFrameDownloadUrls = action({
  args: {
    sessionId: v.id("enrollmentSessions"),
    objectKeys: v.array(v.string()),
    workerToken: v.optional(v.string()),
  },
  handler: async (_ctx, args) => {
    const expectedToken = process.env.MODEL_WORKER_TOKEN;
    if (expectedToken && args.workerToken !== expectedToken) {
      throw new Error("Invalid worker token");
    }
    if (!args.objectKeys.length) throw new Error("At least one frame is required");
    const bucket = requireEnv("R2_BUCKET");
    const expiresIn = Number(process.env.R2_PRESIGN_EXPIRES_SECONDS ?? "300");
    const client = r2Client();
    const prefix = `enrollment/${args.sessionId}/`;
    const downloads = await Promise.all(args.objectKeys.map(async (objectKey) => {
      if (!objectKey.startsWith(prefix)) {
        throw new Error("Frame object key does not belong to the requested session");
      }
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
