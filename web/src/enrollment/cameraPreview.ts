export type CoverSize = { width: number; height: number };

export function coverSize(
  containerWidth: number,
  containerHeight: number,
  mediaWidth: number,
  mediaHeight: number,
): CoverSize | null {
  if (Math.min(containerWidth, containerHeight, mediaWidth, mediaHeight) <= 0) return null;
  const scale = Math.max(containerWidth / mediaWidth, containerHeight / mediaHeight);
  return {
    width: Math.ceil(mediaWidth * scale),
    height: Math.ceil(mediaHeight * scale),
  };
}

export function fitCameraPreview(video: HTMLVideoElement, container: HTMLElement): void {
  const size = coverSize(
    container.clientWidth,
    container.clientHeight,
    video.videoWidth,
    video.videoHeight,
  );
  if (!size) return;
  video.style.width = `${size.width}px`;
  video.style.height = `${size.height}px`;
}
