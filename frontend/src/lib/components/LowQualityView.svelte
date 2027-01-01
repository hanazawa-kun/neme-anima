<script lang="ts">
  import * as api from "$lib/api";
  import { toasts } from "$lib/stores/toasts.svelte";
  import { detectionsStore } from "$lib/stores/detections.svelte";
  import type { Detection } from "$lib/types";
  import DetectionTile from "./DetectionTile.svelte";
  import FullFrameModal from "./FullFrameModal.svelte";

  type Props = { slug: string };
  const { slug }: Props = $props();

  type Order = "name" | "sharpness_asc" | "sharpness_desc" | "frame";
  let items = $state<Detection[]>([]);
  let total = $state(0);
  let order = $state<Order>("sharpness_asc");
  let loading = $state(true);
  let picked = $state<Set<string>>(new Set());
  let fullFrame = $state<string | null>(null);
  let busy = $state(false);
  let token = 0;

  const reasons = $derived(detectionsStore.summary?.low_quality_reasons ?? {});

  async function load() {
    const t = ++token;
    loading = true;
    try {
      const page = await api.listDetections(slug, { status: "low_quality", order, limit: 600 });
      if (t !== token) return;
      items = page.items;
      total = page.total;
      picked = new Set([...picked].filter((f) => page.items.some((i) => i.filename === f)));
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      if (t === token) loading = false;
    }
  }

  $effect(() => {
    void slug;
    void order;
    void load();
  });

  function toggle(fn: string) {
    const next = new Set(picked);
    if (next.has(fn)) next.delete(fn); else next.add(fn);
    picked = next;
  }

  async function deleteSelected() {
    const names = [...picked];
    if (names.length === 0) return;
    if (!confirm(`Delete ${names.length} low-quality crop${names.length === 1 ? "" : "s"} from disk? This cannot be undone.`)) return;
    busy = true;
    try {
      const r = await api.bulkDeleteDetections(slug, names);
      toasts.success(`Deleted ${r.deleted}`);
      picked = new Set();
      await load();
      void detectionsStore.refresh(slug);
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      busy = false;
    }
  }

  async function deleteAll() {
    if (!confirm(`Delete ALL ${total} low-quality crops from disk? This cannot be undone.`)) return;
    busy = true;
    try {
      const r = await api.deleteAllLowQuality(slug);
      toasts.success(`Deleted ${r.deleted}`);
      picked = new Set();
      await load();
      void detectionsStore.refresh(slug);
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      busy = false;
    }
  }
</script>

<div class="p-3 flex flex-col gap-2">
  <div class="flex flex-wrap items-center gap-2 text-xs">
    <span class="text-slate-300">{total} crop{total === 1 ? "" : "s"} set aside by the quality gate</span>
    {#each Object.entries(reasons) as [reason, n] (reason)}
      <span class="px-1.5 py-0.5 rounded bg-amber-950/60 border border-amber-800/60 text-amber-200">{reason} · {n}</span>
    {/each}
    <label class="ml-auto flex items-center gap-1 text-slate-400">
      Sort
      <select bind:value={order}
        class="px-1.5 py-1 rounded bg-ink-900 border border-ink-700 text-slate-200">
        <option value="sharpness_asc">Blurriest first</option>
        <option value="sharpness_desc">Sharpest first</option>
        <option value="name">Name</option>
        <option value="frame">Episode / frame</option>
      </select>
    </label>
    {#if picked.size > 0}
      <span class="text-slate-300">{picked.size} selected</span>
      <button type="button" disabled={busy} onclick={deleteSelected}
        class="px-2 py-1 rounded bg-rose-700/80 hover:bg-rose-600 text-white">Delete selected</button>
      <button type="button" onclick={() => (picked = new Set())}
        class="px-2 py-1 rounded bg-ink-800 text-slate-300">Clear</button>
    {/if}
    {#if total > 0}
      <button type="button" disabled={busy} onclick={deleteAll}
        class="px-2 py-1 rounded bg-ink-800 hover:bg-ink-700 text-slate-300"
        title="Delete every crop in output/review/low_quality">Delete all</button>
    {/if}
  </div>

  {#if loading && items.length === 0}
    <p class="text-sm text-slate-400">Loading…</p>
  {:else if total === 0}
    <p class="text-sm text-slate-400 max-w-xl">
      Nothing here. The quality gate only sets crops aside when they are too small, cut off or
      (with <code class="text-slate-300">quality.min_edge_sharpness</code> above 0) too blurry. Nothing is
      ever deleted by the gate itself.
    </p>
  {:else}
    <div class="grid gap-2" style="grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));">
      {#each items as it (it.filename)}
        <DetectionTile
          {slug} item={it} showQuality selected={picked.has(it.filename)}
          onselect={() => toggle(it.filename)}
          onfullframe={() => (fullFrame = it.filename)}
        />
      {/each}
    </div>
    {#if total > items.length}
      <p class="text-[11px] text-slate-500">Showing the first {items.length} of {total}.</p>
    {/if}
  {/if}
</div>

{#if fullFrame}
  <FullFrameModal {slug} filename={fullFrame} onclose={() => (fullFrame = null)} />
{/if}
