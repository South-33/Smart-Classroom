export function coverSize(sourceWidth: number, sourceHeight: number, viewportWidth: number, viewportHeight: number) {
  if (sourceWidth <= 0 || sourceHeight <= 0 || viewportWidth <= 0 || viewportHeight <= 0) return null;
  const scale = Math.max(viewportWidth / sourceWidth, viewportHeight / sourceHeight);
  return {
    width: Math.ceil(sourceWidth * scale),
    height: Math.ceil(sourceHeight * scale),
  };
}
