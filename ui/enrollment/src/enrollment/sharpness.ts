// Measure detail in the face itself, not the hair/background around it.
// Values are from a 160px grayscale face crop; this is an inexpensive
// candidate-only check, never run in the continuous tracking loop.
const SIDE = 160;
const gray = new Float32Array(SIDE * SIDE);
let context: CanvasRenderingContext2D | null = null;

export const MIN_FACE_SHARPNESS = 120;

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

export function faceSharpness(
  source: HTMLCanvasElement | ImageBitmap,
  bounds: { minX: number; minY: number; maxX: number; maxY: number },
): number {
  if (!context) {
    const sample = document.createElement("canvas");
    sample.width = sample.height = SIDE;
    context = sample.getContext("2d", { willReadFrequently: true });
  }
  if (!context) return 0;
  const w = bounds.maxX - bounds.minX;
  const h = bounds.maxY - bounds.minY;
  if (w <= 0 || h <= 0) return 0;
  // Inset excludes high-contrast hair/background and retains eyes, nose,
  // cheeks and mouth. Source pixels, not the downscaled tracking view.
  context.drawImage(
    source,
    (bounds.minX + w * .08) * source.width,
    (bounds.minY + h * .08) * source.height,
    w * .84 * source.width,
    h * .84 * source.height,
    0, 0, SIDE, SIDE,
  );
  const rgba = context.getImageData(0, 0, SIDE, SIDE).data;
  for (let i = 0, p = 0; p < gray.length; p++, i += 4) {
    gray[p] = rgba[i] * .299 + rgba[i + 1] * .587 + rgba[i + 2] * .114;
  }
  return Math.round(laplacianVariance(gray, SIDE));
}
