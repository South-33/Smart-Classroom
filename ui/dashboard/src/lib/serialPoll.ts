export type PollCurrent = () => boolean;

export function startSerialPoll(
  task: (isCurrent: PollCurrent) => Promise<void>,
  delayMs: number | (() => number),
): () => void {
  let active = true;
  let timer: ReturnType<typeof globalThis.setTimeout> | null = null;
  const isCurrent = () => active;
  const nextDelay = () => Math.max(0, typeof delayMs === "function" ? delayMs() : delayMs);

  const run = async () => {
    if (!active) return;
    try {
      if (!globalThis.document?.hidden) await task(isCurrent);
    } catch {
      // Poll tasks own their visible error state. A failed request must not
      // terminate future recovery attempts.
    }
    if (!active) return;
    timer = globalThis.setTimeout(() => void run(), nextDelay());
  };

  void run();
  return () => {
    active = false;
    if (timer !== null) globalThis.clearTimeout(timer);
  };
}
