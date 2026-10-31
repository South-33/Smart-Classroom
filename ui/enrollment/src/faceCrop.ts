export type FacePoint = { x: number; y: number; z?: number };
export type FaceBounds = { minX: number; maxX: number; minY: number; maxY: number };

function clamp(value: number) { return Math.max(0, Math.min(1, value)); }

export function innerFaceBounds(landmarks: readonly FacePoint[]): FaceBounds | null {
  const indices = [33, 133, 145, 159, 263, 362, 374, 386, 1, 2, 61, 291, 13, 14, 17];
  const points = indices.map((index) => landmarks[index]).filter((point): point is FacePoint => !!point);
  if (points.length !== indices.length) return null;
  let minX = Math.min(...points.map((point) => point.x));
  let maxX = Math.max(...points.map((point) => point.x));
  let minY = Math.min(...points.map((point) => point.y));
  let maxY = Math.max(...points.map((point) => point.y));
  const width = maxX - minX;
  const height = maxY - minY;
  if (width <= 0 || height <= 0) return null;
  minX = clamp(minX - width * .08);
  maxX = clamp(maxX + width * .08);
  minY = clamp(minY - height * .18);
  maxY = clamp(maxY + height * .10);
  return { minX, maxX, minY, maxY };
}
