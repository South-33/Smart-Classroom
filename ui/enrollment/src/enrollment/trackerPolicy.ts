export type Delegate = "GPU" | "CPU";

// One bounded trial per tracker, using completed real-face work. Blank warmup
// frames skip the landmark network and cannot establish tracking performance.
export class DelegateTrial {
  private phase: "gpu" | "cpu" | "done";
  private count = 0;
  private total = 0;
  private gpuMs = 0;

  constructor(delegate: Delegate) { this.phase = delegate === "GPU" ? "gpu" : "done"; }

  stop() { this.phase = "done"; }

  observe(ms: number, faces: number): Delegate | null {
    if (this.phase === "done" || faces !== 1 || !Number.isFinite(ms) || ms <= 0) return null;
    if (++this.count === 1) return null; // Exclude each delegate's cold face call.
    // A slow warm CPU call can end the trial early. Its cold call includes
    // model preparation and cannot establish steady tracking performance.
    if (this.phase === "cpu" && ms > this.gpuMs * 2) {
      this.stop();
      return "GPU";
    }
    this.total += ms;
    if (this.count < 4) return null;
    const mean = this.total / 3;
    // Rebuilding a delegate has a startup cost. Spend it only when tracking
    // exceeds two camera intervals; a brief scan does not justify tuning an
    // already responsive GPU at the expense of its first capture.
    if (this.phase === "gpu" && mean > 2 * 1000 / 30) {
      this.gpuMs = mean;
      this.count = this.total = 0;
      this.phase = "cpu";
      return "CPU";
    }
    const revert = this.phase === "cpu" && mean >= this.gpuMs * .85;
    this.stop();
    return revert ? "GPU" : null;
  }
}
