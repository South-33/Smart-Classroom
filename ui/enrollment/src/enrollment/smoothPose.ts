import type { FaceGuidanceResult, FaceLandmark } from "../faceGuidance";

// One Euro filtering: stable while the student holds still, responsive during
// a turn. This affects guidance only; saved photos always use raw inference.
const POINTS = [33, 263, 1, 61, 291];
type Axis = "yaw" | "pitch" | "roll";
const AXES: Axis[] = ["yaw", "pitch", "roll"];

export function createPoseSmoother() {
  let previousTime: number | null = null;
  let previousRaw: FaceGuidanceResult | null = null;
  let previousFiltered: FaceGuidanceResult | null = null;
  let previousPoints: FaceLandmark[] | null = null;
  const speed = { yaw: 0, pitch: 0, roll: 0 };
  const alpha = (hz: number, dt: number) => 1 - Math.exp(-2 * Math.PI * hz * dt);

  const reset = () => {
    previousTime = null;
    previousRaw = previousFiltered = null;
    previousPoints = null;
    for (const axis of AXES) speed[axis] = 0;
  };

  const next = (face: FaceGuidanceResult, points: FaceLandmark[] | null, time: number) => {
    if (face.faceCount !== 1 || !AXES.every((axis) => Number.isFinite(face[axis]))) {
      reset();
      return { face, points: null };
    }
    if (!previousRaw || !previousFiltered || previousTime === null || time <= previousTime || time - previousTime > 500) {
      previousTime = time;
      previousRaw = previousFiltered = face;
      previousPoints = points;
      return { face, points };
    }
    const dt = (time - previousTime) / 1000;
    const filtered = { ...face };
    for (const axis of AXES) {
      const velocity = (face[axis] - previousRaw[axis]) / dt;
      speed[axis] += alpha(1, dt) * (velocity - speed[axis]);
      const cutoff = 1.5 + .04 * Math.abs(speed[axis]);
      filtered[axis] = previousFiltered[axis] + alpha(cutoff, dt) * (face[axis] - previousFiltered[axis]);
    }
    // Keep the visible framing/lighting feedback steady as well. The raw
    // candidate is checked separately before any photo is accepted.
    const blendQuality = alpha(3, dt);
    for (const key of ["scale", "centerOffset", "darkRatio", "brightRatio"] as const) {
      filtered[key] = previousFiltered[key] + blendQuality * (face[key] - previousFiltered[key]);
    }
    filtered.bounds = { ...face.bounds };
    for (const key of ["minX", "maxX", "minY", "maxY"] as const) {
      filtered.bounds[key] = previousFiltered.bounds[key]
        + blendQuality * (face.bounds[key] - previousFiltered.bounds[key]);
    }
    const shownPoints = points && previousPoints ? [...points] : points;
    if (shownPoints && previousPoints) {
      const blend = alpha(4, dt);
      for (const id of POINTS) {
        const old = previousPoints[id], point = points![id];
        if (old && point) {
          shownPoints[id] = { x: old.x + blend * (point.x - old.x), y: old.y + blend * (point.y - old.y) };
        }
      }
    }
    previousRaw = face;
    previousFiltered = filtered;
    previousPoints = shownPoints;
    previousTime = time;
    return { face: filtered, points: shownPoints };
  };

  return { next, reset };
}
