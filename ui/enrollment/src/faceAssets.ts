import manifest from "../package.json" with { type: "json" };

const base = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + manifest.dependencies["@mediapipe/tasks-vision"];
export const FACE_ASSETS = {
  bundle: base + "/vision_bundle.js",
  wasm: base + "/wasm",
  model: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
};
