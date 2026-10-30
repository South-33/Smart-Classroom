const ENROLLMENT_CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  // Ask for the sharpest practical selfie stream at about 30 FPS, not a
  // hard-coded 720p mode. The browser chooses a supported native camera mode.
  // The FPS floor prevents a 4K/15 FPS mode from winning over 1080p/30 FPS.
  video: {
    facingMode: "user",
    width: { ideal: 4096 },
    height: { ideal: 3072 },
    frameRate: { ideal: 30, min: 24, max: 30 },
  },
  audio: false,
};
const FALLBACK_FRONT_CAMERA: MediaStreamConstraints = {
  video: {
    facingMode: "user",
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 30 },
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

    const open = async () => {
      const options = [
        ENROLLMENT_CAMERA_CONSTRAINTS,
        FALLBACK_FRONT_CAMERA,
        { video: { facingMode: "user" }, audio: false },
        { video: true, audio: false },
      ] satisfies MediaStreamConstraints[];
      for (let i = 0; i < options.length; i++) {
        try {
          return await getStream(options[i]);
        } catch (cause) {
          // Only retry unsupported modes. Never repeat a denied permission
          // request or a device-in-use failure.
          const unsupported = cause instanceof DOMException
            && ["OverconstrainedError", "NotFoundError", "TypeError"].includes(cause.name);
          if (!unsupported || i === options.length - 1) throw cause;
        }
      }
      throw new Error("Unable to open a camera.");
    };
    void open().then(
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
