// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";
import type { SmartCampusStatus } from "../types";
import { Health, loadWindow } from "./Health";

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
});

const gib = 1024 ** 3;
const status: SmartCampusStatus = {
  state:"running",
  streams:{A:{processed:{current_2s:30}},B:{processed:{current_2s:30}}},
  health:{board_power_w:9.4, memory_used_bytes:4*gib,memory_total_bytes:8*gib},
  host_resources:{cpu:{overall_percent:28},gpu:{util_percent:11}},
  recorder:{mode:"background",effective_fps:2,writer_drops:0,retention:{disk_free_bytes:70*gib,reserve_bytes:64*gib}}
};

it("keeps shared telemetry useful without a disk total, sample time or private diagnostics",async()=>{
  await act(async()=>root.render(<Health status={status} samples={[]}/>));
  expect(host.textContent).toContain("30 FPS");
  expect(host.textContent).toContain("2 FPS");
  expect(host.textContent).toContain("0 dropped");
  expect(host.textContent).toContain("Free70.0 GiB");
  expect(host.textContent).toContain("For recording6.0 GiB");
  expect(host.textContent).toContain("11%");
  expect(host.textContent).not.toContain("— total");
});

it("shows used disk separately from recording space above the reserve",async()=>{
  const recorder={...status.recorder, retention:{disk_free_bytes:70*gib,reserve_bytes:64*gib,disk_total_bytes:100*gib}};
  await act(async()=>root.render(<Health status={{...status,recorder}} samples={[]}/>));
  expect(host.textContent).toContain("Used30.0 GiB");
  expect(host.textContent).toContain("For recording6.0 GiB");
});

it("keeps readings and service exceptions visible together on phones", async () => {
  const streams = { ...status.streams, B: {
    processed: { current_2s: 30 }, exposure: { adaptive_exposure_firmware_low_light_active: true },
  } };
  const host_resources = { services: { recorder: { active: false } } };
  await act(async () => root.render(<Health phone status={{ ...status, streams, host_resources }} samples={[]} />));
  expect(host.querySelector(".capacity-heading")?.textContent).toContain("6.0 GiB for recording");
  expect(host.textContent).toContain("70.0 GiB free");
  expect(host.textContent).not.toContain("Low light");
  expect(host.querySelectorAll(".resources > .instruments .load")).toHaveLength(4);
  expect(host.querySelector(".resources")?.textContent).toContain("9.4 W");
  expect(host.textContent).not.toContain("services online");
  expect(host.querySelector(".resources > [role=alert]")?.textContent).toContain("1 service offline");
});

it("separates low light from signal loss and paused recordings",async()=>{
  const value={...status,streams:{...status.streams,A:{processed:{current_2s:30},detector_signal:{enabled:true,usable:false}}},recorder:{...status.recorder,health_allowed:false}};
  await act(async()=>root.render(<Health status={value} samples={[]}/>));
  expect(host.textContent).toContain("Low light");
  expect(host.textContent).toContain("Paused");
  expect(host.textContent).not.toContain("2 FPS");
  expect(host.textContent).not.toContain("Offline");
});

it("distinguishes inactive services from missing measurements",async()=>{
  const services={engine:{active:true},recorder:{active:false},shared:{}};
  await act(async()=>root.render(<Health status={{...status,host_resources:{services}}} samples={[]}/>));
  expect(host.textContent).toContain("1 service offline");
  expect(host.textContent).toContain("1 service with unknown status");
});

it("smooths a measured zero GPU sample without averaging missing readings as zeros",async()=>{
  const sample=(at:number,gpu?:number)=>({host_resources:{sampled_at_monotonic_ns:at,gpu:{util_percent:gpu}}});
  const samples=loadWindow(loadWindow(loadWindow([],sample(1,40)),sample(2)),sample(3,0));
  await act(async()=>root.render(<Health status={sample(3,0)} samples={samples}/>));
  expect(host.textContent).toContain("20%");
  await act(async()=>root.render(<Health status={sample(4)} samples={samples}/>));
  expect(host.textContent).not.toContain("20%");
});

it("does not draw a negative recording allocation below the reserve or imply capacity without telemetry", async () => {
  const retention = { disk_total_bytes: 100*gib, disk_free_bytes: 5*gib, reserve_bytes: 10*gib };
  await act(async () => root.render(<Health status={{...status, recorder: {retention}}} samples={[]} />));
  expect(host.textContent).toContain("Below reserve");
  expect(host.textContent).toContain("For recording0.0 GiB");
  expect(host.querySelector<HTMLElement>(".capacity-bar .reserved")?.style.flexGrow).toBe(String(5*gib));
  await act(async () => root.render(<Health status={null} samples={[]} />));
  expect(host.querySelector(".capacity-bar")).toBeNull();
  expect(host.textContent).toContain("Reading unavailable");
});
