export const ENROLLMENT_CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  // Ideals let each browser choose the closest supported phone or webcam mode.
  video: {
    facingMode: "user",
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 60 },
  },
  audio: false,
};

type FrameAwareVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (callback: () => void) => number;
};

type CameraRequest = (constraints: MediaStreamConstraints) => Promise<MediaStream>;

export function requestCameraStream(timeoutMs = 15_000, request?: CameraRequest): Promise<MediaStream> {
  const mediaDevices = typeof navigator === "undefined" ? undefined : navigator.mediaDevices;
  const getStream = request ?? mediaDevices?.getUserMedia.bind(mediaDevices);
  if (!getStream) {
    return Promise.reject(new Error("Camera access requires a supported browser over HTTPS."));
  }

  return new Promise((resolve, reject) => {
    let settled = false;
    const timeoutId = globalThis.setTimeout(() => {
      settled = true;
      reject(new Error("Camera permission timed out. Tap Try Again and allow camera access."));
    }, timeoutMs);

    void getStream(ENROLLMENT_CAMERA_CONSTRAINTS).then(
      (stream) => {
        if (settled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        settled = true;
        globalThis.clearTimeout(timeoutId);
        resolve(stream);
      },
      (cause: unknown) => {
        if (settled) return;
        settled = true;
        globalThis.clearTimeout(timeoutId);
        reject(cause);
      },
    );
  });
}

export function waitForFirstCameraFrame(video: HTMLVideoElement): Promise<void> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    const paintFallback = () => window.requestAnimationFrame(() => window.requestAnimationFrame(finish));
    const fallbackId = window.setTimeout(paintFallback, 250);
    const frameVideo = video as FrameAwareVideo;
    if (frameVideo.requestVideoFrameCallback) {
      frameVideo.requestVideoFrameCallback(() => {
        window.clearTimeout(fallbackId);
        finish();
      });
    } else {
      window.clearTimeout(fallbackId);
      paintFallback();
    }
  });
}
