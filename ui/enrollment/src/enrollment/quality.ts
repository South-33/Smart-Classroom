import { innerFaceBounds, type FacePoint } from "../faceCrop";

const SIDE = 192;
const TILE = 64;
const gray = new Float32Array(SIDE * SIDE);
let context: CanvasRenderingContext2D | null = null;

export const MIN_FACE_FOCUS = 100;
const MIN_RELATIVE_FACE_FOCUS = .65;
const MAX_RELATIVE_FACE_FOCUS = 200;

export type FaceQuality = {
  focus: number;
  darkRatio: number;
  brightRatio: number;
};

export function requiredFaceFocus(frontalFocus?: number | null): number {
  return Math.min(MAX_RELATIVE_FACE_FOCUS,
    Math.max(MIN_FACE_FOCUS, (frontalFocus ?? 0) * MIN_RELATIVE_FACE_FOCUS));
}

export function tileFocusScore(scores: number[]): number {
  if (!scores.length) return 0;
  scores.sort((a, b) => a - b);
  return Math.round(scores[Math.floor(scores.length / 2)]);
}

export function qualityIssue(quality: FaceQuality | null): "dark" | "bright" | null {
  if (!quality || quality.darkRatio > .30) return "dark";
  if (quality.brightRatio > .20) return "bright";
  return null;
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

export function faceQuality(
  source: HTMLCanvasElement | ImageBitmap,
  landmarks: readonly FacePoint[],
): FaceQuality | null {
  if (!context) {
    const sample = document.createElement("canvas");
    sample.width = sample.height = SIDE;
    context = sample.getContext("2d", { willReadFrequently: true });
  }
  if (!context) return null;
  const bounds = innerFaceBounds(landmarks);
  if (!bounds) return null;
  const width = bounds.maxX - bounds.minX;
  const height = bounds.maxY - bounds.minY;
  if (width <= 0 || height <= 0) return null;
  context.drawImage(
    source,
    bounds.minX * source.width,
    bounds.minY * source.height,
    width * source.width,
    height * source.height,
    0, 0, SIDE, SIDE,
  );
  const rgba = context.getImageData(0, 0, SIDE, SIDE).data;
  let dark = 0, bright = 0;
  for (let i = 0, p = 0; p < gray.length; p++, i += 4) {
    const luma = rgba[i] * .299 + rgba[i + 1] * .587 + rgba[i + 2] * .114;
    gray[p] = luma;
    if (luma <= 25) dark++;
    if (luma >= 235) bright++;
  }
  const scores = [
    tileVariance(0, 0), tileVariance(TILE, 0), tileVariance(TILE * 2, 0),
    tileVariance(0, TILE), tileVariance(TILE, TILE), tileVariance(TILE * 2, TILE),
    tileVariance(0, TILE * 2), tileVariance(TILE, TILE * 2), tileVariance(TILE * 2, TILE * 2),
  ];
  return {
    focus: tileFocusScore(scores),
    darkRatio: dark / gray.length,
    brightRatio: bright / gray.length,
  };
}
