// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useRemoteQuery } from "./useRemoteQuery";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

describe("remote page data", () => {
  let root: Root;
  let host: HTMLDivElement;
  let result: ReturnType<typeof useRemoteQuery<string>>;
  const fetcher = vi.fn<(key: string) => Promise<string>>();
  function Page({ date, active = true }: { date: string; active?: boolean }) {
    result = useRemoteQuery(date, fetcher, { active, intervalMs: 5000, cacheSize: 2 });
    return <span>{result.loading ? "loading" : result.data ?? result.error}</span>;
  }
  async function render(date: string, active = true) {
    await act(async () => root.render(<Page date={date} active={active} />));
  }
  beforeEach(() => {
    Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
    vi.useFakeTimers();
    fetcher.mockReset();
    host = document.createElement("div");
    root = createRoot(host);
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    vi.useRealTimers();
  });
  it("ignores late data for another date and immediately reuses cached data while refreshing", async () => {
    const oldDay = deferred<string>();
    fetcher.mockReturnValueOnce(oldDay.promise).mockResolvedValueOnce("Tuesday");
    await render("Monday");
    await render("Tuesday");
    await act(async () => oldDay.resolve("Monday"));
    expect(host.textContent).toBe("Tuesday");
    fetcher.mockResolvedValueOnce("Wednesday");
    await render("Wednesday");
    const refresh = deferred<string>();
    fetcher.mockReturnValueOnce(refresh.promise);
    await render("Tuesday");
    expect(host.textContent).toBe("Tuesday");
    expect(result.refreshing).toBe(true);
    await act(async () => refresh.resolve("Updated Tuesday"));
    expect(host.textContent).toBe("Updated Tuesday");
  });
  it("settles an initial failure, retries, and preserves data on a refresh failure", async () => {
    fetcher.mockRejectedValueOnce(new Error("Offline"));
    await render("Monday");
    expect(result.loading).toBe(false);
    expect(result.error).toBe("Offline");
    fetcher.mockResolvedValueOnce("Monday");
    await act(async () => result.retry());
    fetcher.mockRejectedValueOnce(new Error("Disconnected"));
    await act(async () => vi.advanceTimersByTimeAsync(5000));
    expect(result.data).toBe("Monday");
    expect(result.loading).toBe(false);
    expect(result.error).toBe("Disconnected");
  });
  it("automatically retries a failed request quickly without user action", async () => {
    fetcher.mockRejectedValueOnce(new Error("Offline")).mockResolvedValueOnce("Monday");
    await render("Monday");
    expect(result.error).toBe("Offline");
    expect(fetcher).toHaveBeenCalledTimes(1);
    await act(async () => vi.advanceTimersByTimeAsync(2000));
    expect(fetcher).toHaveBeenCalledTimes(2);
    expect(result.data).toBe("Monday");
    expect(result.error).toBeUndefined();
  });
  it("does not overlap a slow request or duplicate it when the page reopens", async () => {
    const pending = deferred<string>();
    fetcher.mockReturnValue(pending.promise);
    await render("Monday");
    await act(async () => vi.advanceTimersByTimeAsync(20000));
    await render("Monday", false);
    await render("Monday");
    expect(fetcher).toHaveBeenCalledTimes(1);
    await act(async () => pending.resolve("Monday"));
    expect(result.data).toBe("Monday");
    await render("Monday", false);
    await act(async () => vi.advanceTimersByTimeAsync(20000));
    expect(fetcher).toHaveBeenCalledTimes(1);
  });
  it("evicts old dates and isolates a new connection by remounting", async () => {
    fetcher.mockImplementation(async (key) => key);
    await render("Monday");
    await render("Tuesday");
    await render("Wednesday");
    fetcher.mockReturnValue(new Promise(() => undefined));
    await render("Monday");
    expect(result.loading).toBe(true);
    await act(async () => root.render(<Page key="new-device" date="Wednesday" />));
    expect(result.data).toBeUndefined();
  });
  it("refreshes after a mutation without reusing or publishing an earlier poll", async () => {
    const earlier = deferred<string>();
    const fresh = deferred<string>();
    fetcher.mockReturnValueOnce(earlier.promise).mockReturnValueOnce(fresh.promise);
    await render("Monday");
    await act(async () => result.retry());
    expect(fetcher).toHaveBeenCalledTimes(2);
    await act(async () => earlier.resolve("Before correction"));
    expect(result.data).toBeUndefined();
    await render("Monday", false);
    await render("Monday");
    expect(fetcher).toHaveBeenCalledTimes(2);
    await act(async () => fresh.resolve("After correction"));
    expect(result.data).toBe("After correction");
  });
});
