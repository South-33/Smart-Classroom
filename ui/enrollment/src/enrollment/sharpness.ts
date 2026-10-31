import { innerFaceBounds, type FacePoint } from "../faceCrop";

// Measure detail across the inner face. Several tiles stop one sharp glasses,
// hair or background edge from making a motion-blurred face look acceptable.
const SIDE = 192;
const TILE = 64;
const gray = new Float32Array(SIDE * SIDE);
let context: CanvasRenderingContext2D | null = null;

export const MIN_FACE_FOCUS = 100;
const MIN_RELATIVE_FACE_FOCUS = .65;
const MAX_RELATIVE_FACE_FOCUS = 200;

export function requiredFaceFocus(frontalFocus?: number | null): number {
  return Math.min(MAX_RELATIVE_FACE_FOCUS,
    Math.max(MIN_FACE_FOCUS, (frontalFocus ?? 0) * MIN_RELATIVE_FACE_FOCUS));
}

export function laplacianVariance(pixels: ArrayLike<number>, side: number): number {
  let sum = 0, squares = 0;
  const count = (side - 2) * (side - 2);
  for (let row = 1; row < side - 1; row++) {
    for (let col = 1; col < side - 1; col++) {
      const i = row * side + col;
      const lap = -4 * pixels[i] + pixels[i - 1] + pixels[i + 1]
        + pixels[i - side] + pixels[i + side];
      sum += lap;
      squares += lap * lap;
    }
  }
  return squares / count - (sum / count) ** 2;
}

function tileVariance(startX: number, startY: number): number {
  let sum = 0, squares = 0;
  const count = (TILE - 2) * (TILE - 2);
  for (let y = 1; y < TILE - 1; y++) {
    for (let x = 1; x < TILE - 1; x++) {
      const i = (startY + y) * SIDE + startX + x;
      const lap = -4 * gray[i] + gray[i - 1] + gray[i + 1]
        + gray[i - SIDE] + gray[i + SIDE];
      sum += lap;
      squares += lap * lap;
    }
  }
  return squares / count - (sum / count) ** 2;
}

export function faceFocus(
  source: HTMLCanvasElement | ImageBitmap,
  landmarks: readonly FacePoint[],
): number {
  if (!context) {
    const sample = document.createElement("canvas");
    sample.width = sample.height = SIDE;
    context = sample.getContext("2d", { willReadFrequently: true });
  }
  if (!context) return 0;
  const bounds = innerFaceBounds(landmarks);
  if (!bounds) return 0;
  const w = bounds.maxX - bounds.minX;
  const h = bounds.maxY - bounds.minY;
  if (w <= 0 || h <= 0) return 0;
  // Landmark crop covers only eyes, nose and mouth. Source pixels, not the
  // downscaled tracking view.
  context.drawImage(
    source,
    bounds.minX * source.width,
    bounds.minY * source.height,
    w * source.width,
    h * source.height,
    0, 0, SIDE, SIDE,
  );
  const rgba = context.getImageData(0, 0, SIDE, SIDE).data;
  for (let i = 0, p = 0; p < gray.length; p++, i += 4) {
    gray[p] = rgba[i] * .299 + rgba[i + 1] * .587 + rgba[i + 2] * .114;
  }
  const scores = [
    tileVariance(0, 0), tileVariance(TILE, 0), tileVariance(TILE * 2, 0),
    tileVariance(0, TILE), tileVariance(TILE, TILE), tileVariance(TILE * 2, TILE),
    tileVariance(0, TILE * 2), tileVariance(TILE, TILE * 2), tileVariance(TILE * 2, TILE * 2),
  ].sort((a, b) => a - b);
  // Require both good median detail and enough detail in the weaker tiles.
  // This prevents a few sharp glasses/eye edges from carrying a blurred face.
  return Math.round(Math.min(scores[4], scores[2] * 2));
}
