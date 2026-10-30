// Classic worker: MediaPipe's WASM glue uses importScripts and does not
// initialize reliably from a Vite module worker ("ModuleFactory not set").
let tracker;
let delegate = "GPU";
self.onmessage = async (event) => {
  const { type, assets, frame, timestamp } = event.data;
  if (type === "init") {
    try {
      if (typeof OffscreenCanvas === "undefined") throw new Error("Background canvas unsupported");
      importScripts(assets.bundle);
      const fileset = await self.Vision.FilesetResolver.forVisionTasks(assets.wasm);
      const options = {
        runningMode: "VIDEO", numFaces: 2,
        outputFaceBlendshapes: false, outputFacialTransformationMatrixes: true,
        minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      };
      let canvas;
      const create = async (target) => {
        canvas = new OffscreenCanvas(256, 256);
        canvas.getContext("webgl2", { powerPreference: target === "GPU" ? "high-performance" : "default" });
        return self.Vision.FaceLandmarker.createFromOptions(fileset, {
          canvas, baseOptions: { modelAssetPath: assets.model, delegate: target }, ...options,
        });
      };
      try { tracker = await create("GPU"); }
      catch { delegate = "CPU"; tracker = await create("CPU"); }
      tracker.detectForVideo(new OffscreenCanvas(256, 256), 1);
      const gl = canvas.getContext("webgl2");
      const debug = gl?.getExtension("WEBGL_debug_renderer_info");
      const renderer = gl ? gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : "Unknown";
      self.postMessage({ type: "ready", delegate, renderer });
    } catch (error) {
      self.postMessage({ type: "error", error: String(error) });
    }
    return;
  }
  if (type === "delegate") {
    try {
      await tracker.setOptions({ baseOptions: { delegate: event.data.delegate } });
      delegate = event.data.delegate;
      self.postMessage({ type: "ready", delegate });
    } catch (error) {
      self.postMessage({ type: "error", error: String(error) });
    }
    return;
  }
  if (type !== "frame" || !frame) return;
  try {
    const start = performance.now();
    const result = tracker.detectForVideo(frame, timestamp);
    self.postMessage({ type: "result", result, taskMs: performance.now() - start });
  } catch (error) {
    self.postMessage({ type: "error", error: String(error) });
  } finally {
    frame.close();
  }
};
