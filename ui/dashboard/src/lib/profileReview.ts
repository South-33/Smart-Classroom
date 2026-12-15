import { useCallback, useState } from "react";
import type { FaceGalleryEncounter, FaceGalleryProfile } from "../types";

export function useReviewSources(
  profile: FaceGalleryProfile | undefined,
  encounters: FaceGalleryEncounter[],
  automatic: boolean,
) {
  const [loaded, setLoaded] = useState<Set<string>>(() => new Set());
  const onAvailability = useCallback((id: string, visible: boolean) => {
    setLoaded((current) => {
      if (current.has(id) === visible) return current;
      const next = new Set(current);
      if (visible) next.add(id);
      else next.delete(id);
      return next;
    });
  }, []);
  const captures = encounters.flatMap((e) => e.captures ?? []);
  const eligible = new Map(captures.flatMap((c) =>
    c.eligible === true && c.capture_id ? [[c.capture_id, c.face_sha256] as const] : [],
  ));
  // Confirm every reviewed source, but only count references the server can use.
  const captureIds = [...eligible.keys()];
  const references = automatic ? profile?.selected_capture_ids ?? [] : captureIds;
  const ready = profile?.current_crop_contract === true &&
    (!automatic || (profile.ready_to_review === true && profile.usable_capture_count >= 2 &&
      profile.encounter_ids.length === encounters.length && profile.capture_count === captures.length)) &&
    references.every((id) => eligible.get(id)) &&
    new Set(references.map((id) => eligible.get(id))).size >= 2;
  const blocked = !ready ? "A complete selection needs two distinct usable references."
    : captureIds.some((id) => !loaded.has(id)) ? "All included images must load before naming." : null;
  return { captureIds, blocked, onAvailability };
}
