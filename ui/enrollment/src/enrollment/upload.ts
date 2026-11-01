export function deadline<T>(task: Promise<T>, ms = 20_000): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  const timeout = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error("NETWORK_TIMEOUT")), ms);
  });
  return Promise.race([task, timeout]).finally(() => clearTimeout(timer));
}

export async function putJpeg(
  url: string,
  blob: Blob,
  signal: AbortSignal,
  request: typeof fetch = fetch,
): Promise<void> {
  const controller = new AbortController();
  const cancel = () => controller.abort();
  signal.addEventListener("abort", cancel);
  if (signal.aborted) cancel();
  const timer = setTimeout(cancel, 45_000);
  try {
    const response = await request(url, {
      method: "PUT", headers: { "Content-Type": "image/jpeg" },
      body: blob, signal: controller.signal,
    });
    if (!response.ok) throw new Error("UPLOAD_" + response.status);
  } catch (cause) {
    if (signal.aborted) throw new Error("CANCELED");
    if (cause instanceof Error && cause.message.startsWith("UPLOAD_")) throw cause;
    throw new Error("NETWORK_OR_CORS");
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", cancel);
  }
}
