// Retain the source pixels until the pose decision finishes. Reading the live
// video after an asynchronous inference would capture a different head angle.
export async function freezeCameraFrame(video: HTMLVideoElement) {
  const capturedAt = Date.now();
  const startedAt = performance.now();
  if (typeof createImageBitmap === "function") {
    try {
      const image = await createImageBitmap(video);
      return { image, capturedAt, startedAt, close: () => image.close() };
    } catch (cause) {
      // Some WebKit versions expose the API but do not accept video inputs.
      if (!(cause instanceof TypeError) && !(cause instanceof DOMException && cause.name === "NotSupportedError")) throw cause;
    }
  }
  const image = document.createElement("canvas");
  image.width = video.videoWidth;
  image.height = video.videoHeight;
  image.getContext("2d", { alpha: false })!.drawImage(video, 0, 0);
  return { image, capturedAt: Date.now(), startedAt, close: () => undefined };
}

// Schedule only after the current analysis finishes. Newer camera frames replace
// skipped frames naturally; there is no inference queue and no fixed FPS cap.
export function onCameraFrame(
  video: HTMLVideoElement,
  next: (time: number, mediaTime: number) => void,
  forceAnimationFrame = false,
): () => void {
  if (!forceAnimationFrame && typeof video.requestVideoFrameCallback === "function") {
    // A presented-frame count is a more useful identity for live camera frames
    // than a media timeline timestamp, which may repeat or be coarse.
    const id = video.requestVideoFrameCallback((time, info) => next(time,
      Number.isFinite(info.presentedFrames) ? info.presentedFrames : info.mediaTime));
    return () => video.cancelVideoFrameCallback(id);
  }
  const id = requestAnimationFrame((time) => {
    const count = video.getVideoPlaybackQuality?.().totalVideoFrames;
    next(time, count || video.currentTime);
  });
  return () => cancelAnimationFrame(id);
}
