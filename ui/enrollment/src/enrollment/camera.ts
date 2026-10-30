const ENROLLMENT_CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  // Prefer a shorter frame interval when the browser exposes it. Unsupported
  // cameras may supply 30 FPS; the actual image still has to pass capture checks.
  video: {
    facingMode: "user",
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 60 },
  },
  audio: false,
};
const FALLBACK_FRONT_CAMERA: MediaStreamConstraints = {
  video: {
    facingMode: "user",
    width: { ideal: 1280 },
    height: { ideal: 720 },
    frameRate: { ideal: 60 },
  },
  audio: false,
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
