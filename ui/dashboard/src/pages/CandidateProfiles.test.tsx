// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({
  apiGet: vi.fn(),
  getFaceGalleryCaptureImage: vi.fn(),
  sendControl: vi.fn(),
  setFaceGalleryReviewAction: vi.fn(),
}));
import { apiGet, getFaceGalleryCaptureImage, sendControl, setFaceGalleryReviewAction } from "../api";
import { CandidateProfilesPage } from "./CandidateProfiles";
import { Profiles } from "./Profiles";
import type { FaceGalleryReviewPayload } from "../types";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  vi.mocked(sendControl).mockReset();
  vi.mocked(getFaceGalleryCaptureImage).mockReset();
  vi.mocked(getFaceGalleryCaptureImage).mockResolvedValue("data:image/png;base64,AA==");
  vi.mocked(setFaceGalleryReviewAction).mockReset();
  host = document.createElement("div");
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

function candidateReport(): FaceGalleryReviewPayload {
  return {
    available: true,
    profiles: [{
      profile_id: "candidate-a", display_name: "Unnamed abc123", encounter_id: "encounter-a",
      encounter_ids: ["encounter-a", "encounter-b"], capture_count: 3, usable_capture_count: 2,
      selected_capture_ids: ["capture-a"], suggested_group: true,
      current_crop_contract: true,
      created_at: 1000, last_seen_at: 2000, ready_to_review: true, coverage_complete: false,
      slots: [{ view: "center", label: "Forward", capture_id: "capture-a", selection_score: 0.8 }],
    }],
    encounters: [
      { encounter_id: "encounter-a", captures: [{ capture_id: "capture-a", face_sha256: "pixels-a", eligible: true, selection_score: 0.8, native_face_side_px: 112 }] },
      { encounter_id: "encounter-b", captures: [
        { capture_id: "capture-b", face_sha256: "pixels-b", eligible: true, selection_score: 0.75, native_face_side_px: 80, defects: [] },
        { capture_id: "capture-poor", eligible: false, selection_score: 0.99, native_face_side_px: 45, defects: ["Small native face"] },
      ] },
    ],
  };
}

it("shows exact profile sources and quality without treating suggestions as confirmed", async () => {
  vi.mocked(apiGet).mockResolvedValue(candidateReport());
  await act(async () => root.render(<CandidateProfilesPage active />));
  const profile = host.querySelector<HTMLButtonElement>(".candidate-profile-card");
  await act(async () => profile?.click());
  expect(host.textContent).toContain("suggested group");
  expect(host.textContent).toContain("112 native px");
  expect(host.textContent).toContain("Selection rank");
  expect(host.textContent).toContain("Excluded from enrollment");
  expect(getFaceGalleryCaptureImage).toHaveBeenCalledWith("capture-a");
  expect(host.querySelector<HTMLImageElement>("img.candidate-face")?.src).toContain("data:image/png");
});

it("shows the automatic lifecycle only as a read-only preview", async () => {
  const report = candidateReport();
  report.lifecycle = {
    candidate_id: "adaface-staged-provisional-v2",
    full_profiles_loaded: 6,
    half_profiles: 87,
    locked_half_profiles: 37,
    persisted: false,
  };
  vi.mocked(apiGet).mockResolvedValue(report);
  await act(async () => root.render(<CandidateProfilesPage active />));
  expect(host.textContent).toContain("Automatic lifecycle preview: 87 half profiles, 37 locked, 6 full enrollments competing.");
  expect(host.textContent).toContain("Not yet persisted; automatic profiles are read-only; review groups remain operator-controlled and do not route identities.");
});

async function loadSourceImages() {
  await act(async () => {
    host.querySelectorAll(".candidate-source-faces img").forEach((img) => img.dispatchEvent(new Event("load")));
  });
}

it.each(["ready", "not-ready", "duplicate", "incomplete", "unavailable"])("requires distinct usable automatic references: %s", async (state) => {
  const report = candidateReport();
  report.lifecycle = {
    candidate_id: "adaface-staged-provisional-v4",
    full_profiles_loaded: 6,
    half_profiles: 1,
    locked_half_profiles: 1,
    persisted: true,
  };
  report.lifecycle_profiles = [{
    ...report.profiles![0]!,
    profile_id: "half:encounter-a",
    display_name: "Unnamed encounter-a",
    lifecycle_state: "locked",
    capture_count: 4,
    ready_to_review: state !== "not-ready",
    selected_capture_ids: ["capture-a", "capture-b"],
  }];
  // The full confirmation includes a third quality pass that cannot rescue a bad reference set.
  report.encounters![0].captures!.push({ capture_id: "extra", face_sha256: "pixels-c", eligible: true });
  if (state === "duplicate") report.encounters![1].captures![0].face_sha256 = "pixels-a";
  if (state === "incomplete") report.encounters![1].captures!.pop();
  report.encounters = [...(report.encounters ?? [])].reverse();
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(sendControl).mockResolvedValue({ ok: true });
  await act(async () => root.render(<CandidateProfilesPage active />));
  expect(host.textContent).toContain("Automatic lifecycle state: 1 half profile, 1 locked, 6 full enrollments competing.");
  expect(host.textContent).toContain("Automatic profiles");
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  expect(host.textContent).toContain("persisted automatic half identity");
  expect(host.textContent).not.toContain("Separate person");
  const input = host.querySelector<HTMLInputElement>("#candidate-profile-name")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "Student One");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  const submit = host.querySelector<HTMLButtonElement>(".candidate-profile-name button")!;
  expect(submit.disabled).toBe(true);
  await loadSourceImages();
  if (state === "unavailable") {
    await act(async () => host.querySelector(".candidate-source-faces img")!.dispatchEvent(new Event("error")));
  }
  expect(submit.disabled).toBe(state !== "ready");
  await act(async () => host.querySelector<HTMLFormElement>(".candidate-profile-name")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  if (state !== "ready") {
    expect(sendControl).not.toHaveBeenCalled();
    return;
  }
  expect(sendControl).toHaveBeenCalledWith("face_gallery.promote", {
    encounter_id: "encounter-a",
    label: "Student One",
    confirmed_encounter_ids: ["encounter-a", "encounter-b"],
    capture_ids: ["capture-a", "extra", "capture-b"],
    lifecycle_profile_id: "half:encounter-a",
  });
});

it("filters automatic profiles by lock state, labels mature state, and deletes an automatic profile atomically", async () => {
  const report = candidateReport();
  report.lifecycle = {
    candidate_id: "adaface-staged-provisional-v4",
    full_profiles_loaded: 6,
    half_profiles: 2,
    locked_half_profiles: 1,
    persisted: true,
  };
  report.lifecycle_profiles = [
    {
      ...report.profiles![0]!,
      profile_id: "half:encounter-a",
      display_name: "Unnamed encounter-a",
      lifecycle_state: "locked",
    },
    {
      ...report.profiles![0]!,
      profile_id: "half:encounter-b",
      encounter_id: "encounter-b",
      encounter_ids: ["encounter-b"],
      display_name: "Unnamed encounter-b",
      lifecycle_state: "mature",
    },
  ];
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(setFaceGalleryReviewAction).mockResolvedValue({ ok: true });
  const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
  try {
    await act(async () => root.render(<CandidateProfilesPage active />));
    expect(host.textContent).toContain("Locked half identity");
    expect(host.textContent).not.toContain("Mature half identity");
    expect(host.querySelectorAll(".candidate-profile-card")).toHaveLength(1);
    const allBtn = [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "All (2)");
    await act(async () => allBtn?.click());
    expect(host.textContent).toContain("Mature half identity");
    const lockedBtn = [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "Locked (1)");
    await act(async () => lockedBtn?.click());
    expect(host.querySelectorAll(".candidate-profile-card")).toHaveLength(1);
    expect(host.textContent).not.toContain("Mature half identity");
    await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
    const deleteBtn = [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "Delete profile");
    await act(async () => deleteBtn?.click());
    expect(setFaceGalleryReviewAction).toHaveBeenCalledWith("delete", "encounter-a", undefined, ["encounter-a", "encounter-b"]);
  } finally {
    confirmSpy.mockRestore();
  }
});

it("names only explicitly included encounters and the displayed source faces", async () => {
  vi.mocked(apiGet).mockResolvedValue(candidateReport());
  vi.mocked(sendControl).mockResolvedValue({ ok: true });
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  const input = host.querySelector<HTMLInputElement>("#candidate-profile-name")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "Student One");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await loadSourceImages();
  await act(async () => host.querySelector<HTMLFormElement>(".candidate-profile-name")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  expect(sendControl).toHaveBeenCalledWith("face_gallery.promote", {
    encounter_id: "encounter-a", label: "Student One",
    confirmed_encounter_ids: ["encounter-a", "encounter-b"],
    capture_ids: ["capture-a", "capture-b"],
  });
});

it("separates a suggested encounter through one explicit correction", async () => {
  vi.mocked(apiGet).mockResolvedValue(candidateReport());
  vi.mocked(setFaceGalleryReviewAction).mockResolvedValue({});
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  const separate = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent === "Separate person");
  await act(async () => separate?.click());
  expect(setFaceGalleryReviewAction).toHaveBeenCalledWith("separate", "encounter-a", "encounter-b");
});

it("combines every confirmed member and shows the other profile's sources", async () => {
  const report = candidateReport();
  const first = report.profiles![0]!;
  report.profiles!.push({ ...first, profile_id: "other-profile", encounter_id: "encounter-c",
    display_name: "Unnamed other", encounter_ids: ["encounter-c", "encounter-d"], selected_capture_ids: ["capture-c"] });
  report.encounters!.push(
    { encounter_id: "encounter-c", captures: [{ capture_id: "capture-c", eligible: true, selection_score: 0.8, native_face_side_px: 112 }] },
    { encounter_id: "encounter-d", captures: [{ capture_id: "capture-d", eligible: true, selection_score: 0.8, native_face_side_px: 112 }] },
  );
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(setFaceGalleryReviewAction).mockResolvedValue({});
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  const profilePicker = host.querySelector<HTMLButtonElement>(".candidate-profile-correction .pick")!;
  await act(async () => profilePicker.click());
  const other = [...document.body.querySelectorAll<HTMLButtonElement>(".popover.is-open .opt")]
    .find((button) => button.textContent?.includes("Unnamed other"))!;
  await act(async () => other.click());
  expect(host.textContent).toContain("Check every face in both profiles");
  expect(getFaceGalleryCaptureImage).toHaveBeenCalledWith("capture-d");
  const combine = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent === "Same person");
  await act(async () => combine?.click());
  expect(setFaceGalleryReviewAction).toHaveBeenCalledWith("link", "encounter-a", "encounter-c",
    ["encounter-a", "encounter-b", "encounter-c", "encounter-d"]);
});

it("does not poll profiles while the page is hidden", async () => {
  await act(async () => root.render(<CandidateProfilesPage active={false} />));
  await act(async () => vi.advanceTimersByTimeAsync(30000));
  expect(apiGet).not.toHaveBeenCalled();
});

it("reuses the profile report when the server revision is unchanged", async () => {
  const report = candidateReport();
  report.revision = "profiles-r1";
  vi.mocked(apiGet)
    .mockResolvedValueOnce(report)
    .mockResolvedValue({ available: true, revision: "profiles-r1", unchanged: true });
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => vi.advanceTimersByTimeAsync(10000));
  expect(apiGet).toHaveBeenCalledTimes(2);
  expect(vi.mocked(apiGet).mock.calls[1]![0]).toContain("revision=profiles-r1");
  expect(host.querySelector(".candidate-profile-card")).not.toBeNull();
});

it("keeps rejected evidence inspectable without offering it for enrollment", async () => {
  const report = candidateReport();
  report.profiles![0].usable_capture_count = 0;
  report.profiles![0].ready_to_review = false;
  for (const encounter of report.encounters!) for (const capture of encounter.captures!) capture.eligible = false;
  vi.mocked(apiGet).mockResolvedValue(report);
  await act(async () => root.render(<CandidateProfilesPage active />));
  expect(host.querySelector(".candidate-profile-card")).toBeNull();
  const show = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent?.startsWith("Show excluded profiles"))!;
  await act(async () => show.click());
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")!.click());
  expect(host.textContent).toContain("Needs clearer faces");
  expect(host.textContent).toContain("Excluded from enrollment");
  const input = host.querySelector<HTMLInputElement>("#candidate-profile-name")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "Student One");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect(host.querySelector<HTMLButtonElement>(".candidate-profile-name button")!.disabled).toBe(true);
  await act(async () => host.querySelector<HTMLFormElement>(".candidate-profile-name")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  expect(sendControl).not.toHaveBeenCalled();
});

it("Profiles defaults to Locked, uses lifecycle view, and sends role in one promote call", async () => {
  const report = candidateReport();
  report.lifecycle = {
    candidate_id: "adaface-staged-provisional-v5",
    full_profiles_loaded: 1,
    half_profiles: 2,
    locked_half_profiles: 1,
    persisted: true,
  };
  report.lifecycle_profiles = [
    {
      ...report.profiles![0]!,
      profile_id: "half:locked-one",
      display_name: "Unnamed locked-one",
      selected_capture_ids: ["capture-a", "capture-b"],
      lifecycle_state: "locked",
    },
    {
      ...report.profiles![0]!,
      profile_id: "half:prov-two",
      encounter_id: "encounter-b",
      encounter_ids: ["encounter-b"],
      display_name: "Unnamed prov-two",
      lifecycle_state: "provisional",
    },
  ];
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(sendControl).mockResolvedValue({ ok: true, promoted: true, label: "Dara", roles: ["student"] });
  const status = { enrollment: { identity_states: [] } } as never;
  const notify = vi.fn();

  await act(async () => root.render(<Profiles active visible status={status} notify={notify} />));
  expect(vi.mocked(apiGet).mock.calls[0]![0]).toBe("/api/v1/face-gallery/review?view=lifecycle");
  const cards = host.querySelectorAll<HTMLButtonElement>(".contacts button");
  expect(cards).toHaveLength(1);
  expect(cards[0]!.textContent).toContain("Locked");

  await act(async () => cards[0]!.click());
  await act(async () => {
    host.querySelectorAll(".evidence img").forEach((img) => img.dispatchEvent(new Event("load")));
  });
  const nameInput = host.querySelector<HTMLInputElement>(".review-pane input")!;
  const roleSelect = host.querySelector<HTMLSelectElement>(".review-pane select")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(nameInput, "Dara");
    nameInput.dispatchEvent(new Event("input", { bubbles: true }));
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value")!.set!.call(roleSelect, "student");
    roleSelect.dispatchEvent(new Event("change", { bubbles: true }));
  });
  const form = host.querySelector<HTMLFormElement>(".review-pane form")!;
  await act(async () => form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  await act(async () => form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));

  expect(sendControl).toHaveBeenCalledTimes(1);
  expect(sendControl).toHaveBeenCalledWith("face_gallery.promote", {
    lifecycle_profile_id: "half:locked-one",
    encounter_id: "encounter-a",
    confirmed_encounter_ids: ["encounter-a", "encounter-b"],
    capture_ids: ["capture-a", "capture-b"],
    label: "Dara",
    roles: ["student"],
  });
  expect(notify).toHaveBeenCalledWith("Enrolled Dara");
});
