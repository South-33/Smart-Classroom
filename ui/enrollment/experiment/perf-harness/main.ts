import { loadFaceTracker, type FaceTracker } from "../../src/faceTracker";
import { startScan } from "../../src/enrollment/scan";
import { guidanceHue, smoothGuidanceHeat } from "../../src/enrollment/guidanceHeat";
import { coverSize } from "../../src/enrollment/preview";
import { MIN_FACE_FOCUS, requiredFaceFocus } from "../../src/enrollment/quality";

const params = new URLSearchParams(location.search);
const sourceUrl = params.get("video") ?? "/data/replay-sources/adversarial-fast-motion.MOV";
const video = document.querySelector("#video") as HTMLVideoElement;
const viewport = document.querySelector("#viewport") as HTMLDivElement;
const oval = document.querySelector("#oval") as HTMLDivElement;
const prompt = document.querySelector("#prompt") as HTMLHeadingElement;
const result = document.querySelector("#result") as HTMLPreElement;
const topDot = document.querySelector("#top") as HTMLSpanElement;
const leftDot = document.querySelector("#left") as HTMLSpanElement;
const rightDot = document.querySelector("#right") as HTMLSpanElement;

type Metric = { values: number[]; totalMs: number };
const metric = (): Metric => ({ values: [], totalMs: 0 });
const add = (target: Metric, value: number) => { target.values.push(value); target.totalMs += value; };
function percentile(values: number[], q: number) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) * q)];
}
const summarize = (value: Metric) => ({
  count: value.values.length,
  totalMs: Math.round(value.totalMs * 100) / 100,
  p50Ms: Math.round(percentile(value.values, .5) * 100) / 100,
  p95Ms: Math.round(percentile(value.values, .95) * 100) / 100,
});
function jpeg(canvas: HTMLCanvasElement, quality: number) {
  const began = performance.now();
  return new Promise<{ blob: Blob; ms: number }>((resolve, reject) => canvas.toBlob(
    (blob) => blob ? resolve({ blob, ms: performance.now() - began }) : reject(new Error("JPEG encode failed")),
    "image/jpeg", quality));
}
async function hash(blob: Blob) {
  const began = performance.now();
  await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return performance.now() - began;
}
async function loadVideo() {
  video.src = sourceUrl;
  await new Promise<void>((resolve, reject) => {
    video.addEventListener("loadedmetadata", () => resolve(), { once: true });
    video.addEventListener("error", () => reject(video.error ?? new Error("Video load failed")), { once: true });
    video.load();
  });
  const size = coverSize(video.videoWidth, video.videoHeight, viewport.clientWidth, viewport.clientHeight);
  if (!size) throw new Error("Preview size unavailable");
  video.style.width = `${size.width}px`;
  video.style.height = `${size.height}px`;
}

async function main() {
  const pageBegan = performance.now();
  const trackerPromise = loadFaceTracker(); // Same warm-up point as the production name screen.
  await loadVideo();
  const submitAt = performance.now();
  const tracker = await trackerPromise;
  const trackerReadyAt = performance.now();

  const model = metric(), cadence = metric(), ui = metric(), encode = metric(), digest = metric();
  const longTasks: number[] = [], captures: Array<{
    pose: string; at: number; focus: number; source: HTMLCanvasElement; processing: HTMLCanvasElement;
  }> = [];
  let updates = 0, promptWrites = 0, heatWrites = 0, rawHeatWrites = 0, lastUpdate = 0, completed = false;
  let rawVariation = 0, smoothedVariation = 0;
  const heat = new Map<HTMLElement, { value: number; hue: number; rawHue: number }>();
  const longTaskObserver = typeof PerformanceObserver === "undefined" ? null : new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) longTasks.push(entry.duration);
  });
  try { longTaskObserver?.observe({ type: "longtask", buffered: false }); } catch { /* Browser does not expose long tasks. */ }

  const wrapped: FaceTracker = {
    delegate: tracker.delegate,
    close() {},
    analyze(frame, timestamp) {
      const analysis = tracker.analyze(frame, timestamp);
      add(model, analysis.taskMs);
      return analysis;
    },
  };
  const setHeat = (element: HTMLElement, target: number, elapsedMs: number) => {
    const previous = heat.get(element) ?? { value: target, hue: guidanceHue(target), rawHue: guidanceHue(target) };
    const rawHue = guidanceHue(target);
    const value = smoothGuidanceHeat(previous.value, target, elapsedMs);
    const hue = guidanceHue(value);
    rawVariation += Math.abs(rawHue - previous.rawHue);
    smoothedVariation += Math.abs(hue - previous.hue);
    if (rawHue !== previous.rawHue) rawHeatWrites++;
    if (hue !== previous.hue) {
      element.style.setProperty("--heat", String(hue));
      heatWrites++;
    }
    heat.set(element, { value, hue, rawHue });
  };
  const controller = new AbortController();
  let stop = () => {};
  const scanBegan = performance.now();
  const scanDone = new Promise<void>((resolve, reject) => {
    video.addEventListener("ended", () => resolve(), { once: true });
    stop = startScan({
      video, oval, viewport, tracker: wrapped, signal: controller.signal,
      onUpdate(update) {
        const began = performance.now();
        updates++;
        const elapsed = lastUpdate ? began - lastUpdate : 0;
        if (lastUpdate) add(cadence, elapsed);
        lastUpdate = began;
        if (prompt.textContent !== update.prompt) { prompt.textContent = update.prompt; promptWrites++; }
        setHeat(oval, update.ovalHeat, elapsed);
        setHeat(topDot, update.heat.vertical ?? 0, elapsed);
        setHeat(leftDot, update.heat.left_34 ?? 0, elapsed);
        setHeat(rightDot, update.heat.right_34 ?? 0, elapsed);
        add(ui, performance.now() - began);
      },
      onCapture(capture) {
        captures.push({ pose: capture.pose, at: video.currentTime, focus: capture.face.blurScore,
          source: capture.photo, processing: capture.processing });
      },
      onComplete() { completed = true; resolve(); },
      onError: reject,
    });
  });
  await video.play();
  await scanDone;
  stop();
  longTaskObserver?.disconnect();
  const scanMs = performance.now() - scanBegan;

  let sourceBytes = 0, processingBytes = 0;
  for (const capture of captures) {
    const [source, processing] = await Promise.all([jpeg(capture.source, .92), jpeg(capture.processing, .88)]);
    add(encode, source.ms); add(encode, processing.ms);
    sourceBytes += source.blob.size; processingBytes += processing.blob.size;
    const hashes = await Promise.all([hash(source.blob), hash(processing.blob)]);
    add(digest, hashes[0]); add(digest, hashes[1]);
    capture.source.width = capture.source.height = capture.processing.width = capture.processing.height = 1;
  }

  const mediaSeconds = Math.max(.001, video.currentTime);
  const output = {
    sourceUrl, trackerDelegate: tracker.delegate,
    focusPolicy: { absolute: MIN_FACE_FOCUS, at200: requiredFaceFocus(200), cap: requiredFaceFocus(1000) },
    coldTrackerReadyMs: Math.round((trackerReadyAt - pageBegan) * 100) / 100,
    submitWaitForTrackerMs: Math.round(Math.max(0, trackerReadyAt - submitAt) * 100) / 100,
    completed, scanMs: Math.round(scanMs * 100) / 100, updates,
    trackedFps: Math.round(updates / mediaSeconds * 100) / 100,
    captures: captures.map(({ source: _source, processing: _processing, ...capture }) => capture),
    promptWrites, heatWrites, rawHeatWrites,
    heatVariation: { rawHueDegrees: Math.round(rawVariation), smoothedHueDegrees: Math.round(smoothedVariation) },
    model: summarize(model), cadence: summarize(cadence), ui: summarize(ui),
    encode: summarize(encode), digest: summarize(digest), sourceBytes, processingBytes,
    longTasks: { count: longTasks.length, totalMs: Math.round(longTasks.reduce((a, b) => a + b, 0) * 100) / 100,
      p95Ms: Math.round(percentile(longTasks, .95) * 100) / 100 },
  };
  result.textContent = JSON.stringify(output, null, 2);
  document.title = "DONE";
}

void main().catch((cause) => {
  result.textContent = JSON.stringify({ error: String(cause), stack: cause instanceof Error ? cause.stack : undefined }, null, 2);
  document.title = "FAILED";
});
