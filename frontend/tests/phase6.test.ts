import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, waitFor } from "@testing-library/svelte";
import { tick } from "svelte";
import * as api from "../src/lib/api";
import { framesStore } from "../src/lib/stores/frames.svelte";
import { projectsStore } from "../src/lib/stores/projects.svelte";
import { viewStore } from "../src/lib/stores/view.svelte";
import { detectionsStore } from "../src/lib/stores/detections.svelte";
import CategoryTabs from "../src/lib/components/CategoryTabs.svelte";
import FullFrameModal from "../src/lib/components/FullFrameModal.svelte";
import SettingsTab from "../src/lib/components/SettingsTab.svelte";
import type { DetectionsSummary, ProjectView } from "../src/lib/types";

// Same happy-dom workaround as tagListComponent.test.ts.
beforeAll(() => {
  Object.defineProperty(Comment, Symbol.hasInstance, {
    value(obj: unknown) { return (obj as Node | null)?.nodeType === 8; },
    configurable: true, writable: true,
  });
});
afterAll(() => { delete (Comment as unknown as Record<symbol, unknown>)[Symbol.hasInstance]; });

function mockFetch(handler: (url: string, init?: RequestInit) => { status?: number; body?: unknown }) {
  const calls: { url: string; init?: RequestInit }[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const { status = 200, body = {} } = handler(url, init);
    return new Response(JSON.stringify(body), { status });
  }));
  return calls;
}

describe("api: error text and conflicts", () => {
  it("reads FastAPI's nested detail", () => {
    expect(api.apiMessage(new api.ApiError(409, { detail: "name taken" }))).toBe("name taken");
    expect(api.apiMessage(new api.ApiError(409, { detail: { message: "same frame", conflicts: 2 } })))
      .toBe("same frame");
    expect(api.apiMessage(new Error("boom"))).toBe("Error: boom");
  });

  it("counts co-occurring pairs only for a 409 that carries them", () => {
    expect(api.conflictCount(new api.ApiError(409, { detail: { message: "x", conflicts: 3 } }))).toBe(3);
    expect(api.conflictCount(new api.ApiError(409, { detail: "name taken" }))).toBe(0);
    expect(api.conflictCount(new api.ApiError(400, { detail: { conflicts: 3 } }))).toBe(0);
    expect(api.conflictCount(new Error("x"))).toBe(0);
  });
});

describe("api: Fase 6 requests", () => {
  afterAll(() => vi.unstubAllGlobals());

  it("builds image URLs from the slug and an encoded filename", () => {
    expect(api.fullFrameUrl("my proj", "ep01__s0 t1.png"))
      .toBe("/api/projects/my%20proj/detections/ep01__s0%20t1.png/full-frame");
    expect(api.detectionThumbUrl("p", "a", 96)).toBe("/api/projects/p/detections/a/thumb?size=96");
  });

  it("merge sends the surviving id first and never forces by default", async () => {
    const calls = mockFetch(() => ({ body: { id: "cluster_001" } }));
    await api.mergeClusters("p", ["cluster_001", "cluster_002"], { name: "Aqua" });
    expect(calls[0].url).toBe("/api/projects/p/clusters/merge");
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({
      ids: ["cluster_001", "cluster_002"], name: "Aqua", force: false,
    });
  });

  it("rename uses PATCH and move distinguishes an existing and a new cluster", async () => {
    const calls = mockFetch(() => ({ body: {} }));
    await api.renameCluster("p", "cluster_001", "Megumin");
    expect(calls[0].init?.method).toBe("PATCH");
    const t = [{ video_stem: "ep01", scene_idx: 0, tracklet_id: 1 }];
    await api.moveTracklets("p", t, { newName: "Solo", force: true });
    expect(JSON.parse(String(calls[1].init?.body))).toMatchObject({ new_name: "Solo", force: true });
    await api.assignTracklets("p", t, { to: "cluster_002" });
    expect(calls[2].url).toBe("/api/projects/p/clusters/assign");
  });

  it("list sends status/order/limit as query parameters", async () => {
    const calls = mockFetch(() => ({ body: { total: 0, items: [] } }));
    await api.listDetections("p", { status: "low_quality", order: "sharpness_asc", limit: 50 });
    expect(calls[0].url).toBe("/api/projects/p/detections?status=low_quality&order=sharpness_asc&limit=50");
  });
});

describe("Settings", () => {
  it("requires Save before using edited thresholds as defaults", async () => {
    let project: ProjectView = {
      slug: "p", name: "P", folder: "/p", created_at: "", sources: [], refs: [],
      characters: [], thresholds_overrides: {}, source_root: null, pause_before_tag: true,
      auto_delete_rejected: false, tag_autocomplete: true, manual_crop_enabled: false,
      rejected_count: 0, inside_code_folder: false,
      llm: { enabled: false, endpoint: "http://localhost:1234", model: "", prompt: "",
        api_key: "", disable_thinking: false },
    };
    projectsStore.active = project;
    const calls = mockFetch((url, init) => {
      if (url === "/api/projects/p" && init?.method === "PATCH") {
        project = { ...project, ...JSON.parse(String(init.body)) };
        return { body: project };
      }
      if (url === "/api/projects/p/defaults/thresholds") return { body: project.thresholds_overrides };
      if (url === "/api/projects") return { body: [] };
      return { body: {} };
    });
    const view = render(SettingsTab);
    try {
      const crop = view.getByRole<HTMLInputElement>("switch", { name: "Manual crop" });
      const defaults = view.getByRole<HTMLButtonElement>("button", { name: "Use saved thresholds as defaults" });
      expect(crop.checked).toBe(false);

      await fireEvent.input(view.getByRole("textbox", { name: "frame_stride" }), { target: { value: "8" } });
      await fireEvent.change(crop, { target: { checked: true } });
      expect(view.getByText("Unsaved changes")).toBeTruthy();
      expect(viewStore.settingsDirty).toBe(true);
      expect(defaults.disabled).toBe(true);
      expect(projectsStore.active?.thresholds_overrides).toEqual({});

      await fireEvent.click(view.getByRole("button", { name: "Save", exact: true }));
      await waitFor(() => expect(view.getByText("All changes saved")).toBeTruthy());
      expect(viewStore.settingsDirty).toBe(false);
      expect(project.manual_crop_enabled).toBe(true);
      expect(project.thresholds_overrides).toEqual({ detect: { frame_stride: 8 } });
      expect(defaults.disabled).toBe(false);
      await fireEvent.click(defaults);
      await waitFor(() => expect(view.getByText(/Custom defaults are saved/)).toBeTruthy());
      expect(calls.find((call) => call.url.endsWith("/p/defaults/thresholds"))?.init?.method).toBe("PUT");
    } finally {
      view.unmount();
      projectsStore.active = null;
      vi.unstubAllGlobals();
    }
  });
});

describe("framesStore: switching project", () => {
  beforeEach(() => {
    framesStore.items = [];
    framesStore.itemsSlug = null;
  });

  it("drops the old grid and never tags old items with the new slug", async () => {
    const frame = (fn: string) => ({
      filename: fn, kept: true, video_stem: "ep01", scene_idx: 0, tracklet_id: 1, frame_idx: 1,
      timestamp_seconds: 0, ccip_distance: 0, score: 1, character_slug: "x",
      has_description: false, has_tags: false, has_crop: false,
    });
    let release: (() => void) | null = null;
    const slow = new Promise<void>((r) => { release = r; });
    mockFetch((url) => {
      if (url.includes("/projects/a/")) return { body: { items: [frame("a1")], total: 1, unsorted_total: 0 } };
      return { body: { items: [frame("b1")], total: 1, unsorted_total: 0 } };
    });
    await framesStore.refresh("a", {});
    expect(framesStore.itemsSlug).toBe("a");
    expect(framesStore.items.map((i) => i.filename)).toEqual(["a1"]);

    const pending = framesStore.refresh("b", {});
    // synchronous part of refresh("b"): the old project's tiles are already gone
    expect(framesStore.items).toEqual([]);
    expect(framesStore.itemsSlug).toBeNull();
    await pending;
    expect(framesStore.itemsSlug).toBe("b");
    void slow; void release;
  });
});

describe("CategoryTabs", () => {
  const summary = (): DetectionsSummary => ({
    counts: { matched: 12, unmatched: 9, low_quality: 3, duplicate: 0 },
    matched_by_character: {}, low_quality_reasons: {}, clusters: 4, clustered_tracklets: 9,
    edited_clusters: 1, unclustered: 0, frames: 5, full_frames: 5,
  });

  it("shows matched / discovered / low-quality counts and no other category", async () => {
    detectionsStore.summary = summary();
    const { getByRole, queryByText } = render(CategoryTabs);
    expect(getByRole("tab", { name: /Matched\s*12/ })).toBeTruthy();
    expect(getByRole("tab", { name: /Discovered\s*4/ })).toBeTruthy();
    expect(getByRole("tab", { name: /Low quality\s*3/ })).toBeTruthy();
    expect(getByRole("tablist").querySelectorAll("[role=tab]").length).toBe(3);
    expect(queryByText(/uncertain/i)).toBeNull();
  });

  it("switches the category", async () => {
    detectionsStore.summary = summary();
    viewStore.framesCategory = "matched";
    const { getByRole } = render(CategoryTabs);
    await fireEvent.click(getByRole("tab", { name: /Low quality/ }));
    await tick();
    expect(viewStore.framesCategory).toBe("low_quality");
  });
});

describe("FullFrameModal", () => {
  const detail = (available: boolean) => ({
    filename: "ep01__s000_t000_f000010", video_stem: "ep01", scene_idx: 0, tracklet_id: 0,
    status: "unmatched", character_slug: "", ccip_distance: 0, edge_sharpness: 10, quality: "",
    score: 1, bbox: [10, 20, 50, 90], frame_no: 11, frame_idx: 10, timestamp_seconds: 61.5,
    has_full_frame: available, cluster_id: "cluster_001",
    full_frame: { available, size: available ? [640, 360] : null },
    siblings: [
      { filename: "ep01__s000_t000_f000010", bbox: [10, 20, 50, 90], status: "unmatched", character_slug: "" },
      { filename: "ep01__s000_t001_f000010", bbox: [100, 20, 150, 90], status: "matched", character_slug: "x" },
    ],
  });

  it("outlines the crop and its neighbours on the source frame", async () => {
    mockFetch(() => ({ body: detail(true) }));
    const { findByText, container } = render(FullFrameModal, {
      slug: "p", filename: "ep01__s000_t000_f000010", onclose: () => {},
    });
    expect(await findByText(/ep01 · frame 11 · 0:01:01\.5/)).toBeTruthy();
    expect(container.querySelectorAll("svg rect").length).toBe(2); // this crop + one neighbour
    expect(container.querySelector("svg image")?.getAttribute("href"))
      .toBe("/api/projects/p/detections/ep01__s000_t000_f000010/full-frame");
  });

  it("explains a missing full frame instead of showing a broken image", async () => {
    mockFetch(() => ({ body: detail(false) }));
    const { findByText, container } = render(FullFrameModal, {
      slug: "p", filename: "ep01__s000_t000_f000010", onclose: () => {},
    });
    expect(await findByText(/No full frame was saved/)).toBeTruthy();
    expect(container.querySelector("svg")).toBeNull();
  });

  it("closes on Escape without reaching the modal underneath", async () => {
    mockFetch(() => ({ body: detail(true) }));
    const onclose = vi.fn();
    const below = vi.fn();
    window.addEventListener("keydown", below);
    render(FullFrameModal, { slug: "p", filename: "ep01__s000_t000_f000010", onclose });
    await fireEvent.keyDown(window, { key: "Escape" });
    window.removeEventListener("keydown", below);
    expect(onclose).toHaveBeenCalled();
    expect(below).not.toHaveBeenCalled();
  });
});
