export type FacePoint = { x: number; y: number; z?: number };
export type FaceBounds = { minX: number; maxX: number; minY: number; maxY: number };
const INNER_FACE_POINTS = [33, 133, 145, 159, 263, 362, 374, 386, 1, 2, 61, 291, 13, 14, 17] as const;

function clamp(value: number) { return Math.max(0, Math.min(1, value)); }

export function innerFaceBounds(landmarks: readonly FacePoint[]): FaceBounds | null {
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const index of INNER_FACE_POINTS) {
    const point = landmarks[index];
    if (!point) return null;
    minX = Math.min(minX, point.x);
    maxX = Math.max(maxX, point.x);
    minY = Math.min(minY, point.y);
    maxY = Math.max(maxY, point.y);
  }
  const width = maxX - minX;
  const height = maxY - minY;
  if (width <= 0 || height <= 0) return null;
  minX = clamp(minX - width * .08);
  maxX = clamp(maxX + width * .08);
  minY = clamp(minY - height * .18);
  maxY = clamp(maxY + height * .10);
  return { minX, maxX, minY, maxY };
}
