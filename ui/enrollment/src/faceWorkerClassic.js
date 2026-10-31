// MediaPipe's WASM loader uses importScripts in a classic worker.
// A Vite module worker still fails with "ModuleFactory not set" in tasks-vision 1.2.0.
let tracker;
let delegate = "GPU";

self.onmessage = async ({ data }) => {
  if (data.type === "init") {
    try {
      if (typeof OffscreenCanvas === "undefined") throw new Error("OffscreenCanvas unavailable");
      importScripts(data.assets.bundle);
      const fileset = await self.Vision.FilesetResolver.forVisionTasks(data.assets.wasm);
      const create = async (target) => {
        const instance = await self.Vision.FaceLandmarker.createFromOptions(fileset, {
          canvas: new OffscreenCanvas(512, 512),
          baseOptions: { modelAssetPath: data.assets.model, delegate: target },
          runningMode: "VIDEO", numFaces: 2,
          outputFaceBlendshapes: false, outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: .5, minFacePresenceConfidence: .5,
          minTrackingConfidence: .5,
        });
        try { instance.detectForVideo(new OffscreenCanvas(256, 256), 1); }
        catch (cause) { instance.close(); throw cause; }
        return instance;
      };
      try { tracker = await create("GPU"); }
      catch { delegate = "CPU"; tracker = await create("CPU"); }
      self.postMessage({ type: "ready", delegate });
    } catch (cause) {
      self.postMessage({ type: "error", error: String(cause) });
    }
    return;
  }
  if (data.type !== "frame") return;
  const { frame, timestamp } = data;
  try {
    const started = performance.now();
    const result = tracker.detectForVideo(frame, timestamp);
    self.postMessage({ type: "result", result, taskMs: performance.now() - started });
  } catch (cause) {
    self.postMessage({ type: "error", error: String(cause) });
  } finally {
    frame.close();
  }
};
