import { innerFaceBounds, type FacePoint } from "../faceCrop";

export type FaceLighting = {
  darkRatio: number;
  brightRatio: number;
};

const WIDTH = 32;
const HEIGHT = 24;
let context: CanvasRenderingContext2D | null = null;

export function faceLighting(
  source: HTMLCanvasElement | ImageBitmap,
  landmarks: readonly FacePoint[],
): FaceLighting | null {
  if (!context) {
    const sample = document.createElement("canvas");
    sample.width = WIDTH;
    sample.height = HEIGHT;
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
    0, 0, WIDTH, HEIGHT,
  );
  const data = context.getImageData(0, 0, WIDTH, HEIGHT).data;
  let dark = 0, bright = 0;
  for (let i = 0; i < data.length; i += 4) {
    const luma = data[i] * .299 + data[i + 1] * .587 + data[i + 2] * .114;
    if (luma <= 25) dark++;
    if (luma >= 235) bright++;
  }
  const pixels = WIDTH * HEIGHT;
  return { darkRatio: dark / pixels, brightRatio: bright / pixels };
}

export function lightingIssue(lighting: FaceLighting | null): "dark" | "bright" | null {
  if (!lighting || lighting.darkRatio > .30) return "dark";
  if (lighting.brightRatio > .20) return "bright";
  return null;
}
