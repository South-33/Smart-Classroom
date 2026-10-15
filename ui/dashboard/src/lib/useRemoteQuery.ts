import { useCallback, useEffect, useRef, useState } from "react";
import { startSerialPoll } from "./serialPoll";

// Each mounted page owns its cache. Connection changes remount pages, so data
// from one device can never populate another device's attendance or catalog.
export function useRemoteQuery<T>(
  key: string,
  fetcher: (key: string) => Promise<T>,
  { active, intervalMs, cacheSize = 14 }: { active: boolean; intervalMs: number; cacheSize?: number },
) {
  const cache = useRef(new Map<string, T>());
  const pending = useRef(new Map<string, Promise<T>>());
  const [snapshot, setSnapshot] = useState<{ key: string; data?: T; error?: string; refreshing: boolean }>({ key, refreshing: false });
  const [revision, setRevision] = useState(0);
  const retry = useCallback(() => {
    // A mutation needs a new read even if an earlier poll is still in flight.
    pending.current.delete(key);
    setRevision((value) => value + 1);
  }, [key]);

  useEffect(() => {
    if (!active) return;
    let failed = false;
    return startSerialPoll(async (isCurrent) => {
      const data = cache.current.get(key);
      setSnapshot((previous) => ({ key, data, error: previous.key === key ? previous.error : undefined, refreshing: true }));
      try {
        let request = pending.current.get(key);
        if (!request) {
          request = fetcher(key);
          pending.current.set(key, request);
          const currentRequest = request;
          void request.finally(() => {
            if (pending.current.get(key) === currentRequest) pending.current.delete(key);
          }).catch(() => undefined);
        }
        const next = await request;
        if (!isCurrent()) return;
        cache.current.delete(key);
        cache.current.set(key, next);
        while (cache.current.size > cacheSize) cache.current.delete(cache.current.keys().next().value!);
        failed = false;
        setSnapshot({ key, data: next, refreshing: false });
      } catch (error) {
        if (!isCurrent()) return;
        failed = true;
        setSnapshot({ key, data, error: error instanceof Error ? error.message : String(error), refreshing: false });
      }
    }, () => failed ? Math.min(2000, intervalMs) : intervalMs);
  }, [active, cacheSize, fetcher, intervalMs, key, revision]);

  const current = snapshot.key === key ? snapshot : { key, data: cache.current.get(key), refreshing: active };
  return {
    data: current.data,
    error: current.error,
    loading: active && current.data === undefined && !current.error,
    refreshing: current.refreshing,
    retry,
  };
}
