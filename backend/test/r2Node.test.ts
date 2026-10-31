import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { after, before, test } from "node:test";
import { setImmediate } from "node:timers/promises";
import { S3Client, type GetObjectCommand } from "@aws-sdk/client-s3";
import { verifyFrameObjects } from "../convex/r2Node.ts";

type Frame = { objectKey: string; expectedSha256?: string; expectedSizeBytes?: number };
type Result = { objectKey: string; status: string; error?: string; sha256?: string; sizeBytes?: number };
const verify = (verifyFrameObjects as unknown as {
  _handler(ctx: unknown, args: { frames: Frame[] }): Promise<{ results: Result[] }>;
})._handler;
const bytes = Buffer.from("a streamed enrollment image");
const hash = createHash("sha256").update(bytes).digest("hex");
const frame = (objectKey: string): Frame => ({ objectKey, expectedSha256: hash, expectedSizeBytes: bytes.length });
const vars = ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"];
const original = vars.map(key => process.env[key]);
before(() => vars.forEach(key => { process.env[key] = "local-test"; }));
after(() => vars.forEach((key, i) => {
  if (original[i] === undefined) delete process.env[key]; else process.env[key] = original[i];
}));
async function* body() { yield bytes.subarray(0, 6); yield bytes.subarray(6); }

test("overlaps four reads, preserves order, and bounds a larger enrollment", async t => {
  const pending = new Map<string, () => void>();
  const sent: string[] = [];
  t.mock.method(S3Client.prototype, "send", async (command: GetObjectCommand) => {
    const key = command.input.Key as string;
    sent.push(key);
    await new Promise<void>(resolve => pending.set(key, resolve));
    return { Body: body() };
  });
  const task = verify({}, { frames: Array.from({ length: 9 }, (_, i) => frame(String(i))) });
  await setImmediate();
  assert.deepEqual(sent, ["0", "1", "2", "3"]);
  for (const key of ["3", "1", "2", "0"]) pending.get(key)!();
  await setImmediate();
  assert.deepEqual(sent, ["0", "1", "2", "3", "4", "5", "6", "7"]);
  for (const key of ["7", "4", "6", "5"]) pending.get(key)!();
  await setImmediate();
  assert.equal(sent.length, 9);
  pending.get("8")!();
  const { results } = await task;
  assert.deepEqual(results.map(r => r.objectKey), Array.from({ length: 9 }, (_, i) => String(i)));
  assert.ok(results.every(r => r.status === "verified" && r.sha256 === hash && r.sizeBytes === bytes.length));
});

test("keeps hash/size checks and isolates missing, failed, and interrupted reads", async t => {
  t.mock.method(S3Client.prototype, "send", async (command: GetObjectCommand) => {
    const key = command.input.Key;
    if (key === "missing") throw Object.assign(new Error("missing"), { name: "NoSuchKey" });
    if (key === "failed") throw new Error("unavailable");
    if (key === "empty") return {};
    if (key === "interrupted") return { Body: (async function* () { yield bytes; throw new Error("stream failed"); })() };
    return { Body: body() };
  });
  const { results } = await verify({}, { frames: [
    frame("good"), { ...frame("wrong-size"), expectedSizeBytes: 1 },
    { ...frame("wrong-hash"), expectedSha256: "0".repeat(64) }, { objectKey: "no-manifest" },
    frame("missing"), frame("failed"), frame("empty"), frame("interrupted"),
  ] });
  assert.deepEqual(results.map(r => [r.status, r.error]), [
    ["verified", undefined], ["corrupt", "manifest_mismatch"], ["corrupt", "manifest_mismatch"],
    ["corrupt", "missing_upload_manifest"], ["missing", "not_found"], ["corrupt", "read_failed"],
    ["missing", "empty_body"], ["corrupt", "read_failed"],
  ]);
});
