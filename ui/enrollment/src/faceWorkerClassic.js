// Classic worker: MediaPipe's WASM glue uses importScripts and does not
// initialize reliably from a Vite module worker ("ModuleFactory not set").
let tracker;
let delegate = "GPU";
self.onmessage = async (event) => {
  const { type, version, frame, timestamp } = event.data;
  if (type === "init") {
    try {
      const base = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + version;
      importScripts(base + "/vision_bundle.js");
      const fileset = await self.Vision.FilesetResolver.forVisionTasks(base + "/wasm");
      const options = {
        runningMode: "VIDEO", numFaces: 2,
        outputFaceBlendshapes: false, outputFacialTransformationMatrixes: true,
        minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      };
      try {
        tracker = await self.Vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "GPU",
          },
          ...options,
        });
      } catch {
        delegate = "CPU";
        tracker = await self.Vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "CPU",
          },
          ...options,
        });
      }
      tracker.detectForVideo(new OffscreenCanvas(256, 256), 1);
      self.postMessage({ type: "ready", delegate });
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
    self.postMessage({ type: "result", result: tracker.detectForVideo(frame, timestamp) });
  } catch (error) {
    self.postMessage({ type: "error", error: String(error) });
  } finally {
    frame.close();
  }
};
