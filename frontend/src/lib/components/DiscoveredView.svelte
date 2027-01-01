<script lang="ts">
  import * as api from "$lib/api";
  import { toasts } from "$lib/stores/toasts.svelte";
  import { detectionsStore } from "$lib/stores/detections.svelte";
  import type { ClusterInfo, ClusterMember, TrackletRef } from "$lib/types";
  import DetectionTile from "./DetectionTile.svelte";
  import FullFrameModal from "./FullFrameModal.svelte";

  type Props = { slug: string };
  const { slug }: Props = $props();

  const UNCLUSTERED = "__unclustered__";

  let clusters = $state<ClusterInfo[]>([]);
  let unclustered = $state(0);
  let problems = $state<string[]>([]);
  let loading = $state(true);
  let openId = $state<string | null>(null);
  let members = $state<ClusterMember[]>([]);
  let membersTotal = $state(0);
  let mergePick = $state<string[]>([]); // click order: the first one survives
  let picked = $state<Set<string>>(new Set()); // filenames of selected crops
  let fullFrame = $state<string | null>(null);
  let editing = $state(false);
  let nameDraft = $state("");
  let mergeName = $state("");
  let moveTarget = $state("");
  let busy = $state(false);
  let undoable = $state<{ label: string; steps: number } | null>(null);
  let token = 0;

  const open = $derived(clusters.find((c) => c.id === openId) ?? null);
  const inUnclustered = $derived(openId === UNCLUSTERED);

  async function loadList(keepOpen = true) {
    const t = ++token;
    try {
      const r = await api.listClusters(slug);
      if (t !== token) return;
      clusters = r.items;
      unclustered = r.unclustered;
      problems = r.problems;
      undoable = r.undo ?? null;
      mergePick = mergePick.filter((id) => r.items.some((c) => c.id === id));
      if (!keepOpen || (openId !== UNCLUSTERED && !r.items.some((c) => c.id === openId))) {
        openId = r.items[0]?.id ?? (r.unclustered > 0 ? UNCLUSTERED : null);
      }
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      if (t === token) loading = false;
    }
    await loadMembers();
    void detectionsStore.refresh(slug);
  }

  async function loadMembers() {
    picked = new Set();
    editing = false;
    const id = openId;
    if (!id) {
      members = [];
      membersTotal = 0;
      return;
    }
    try {
      const page = id === UNCLUSTERED
        ? await api.listUnclustered(slug)
        : (await api.getCluster(slug, id)).page;
      if (id !== openId) return;
      members = page.items;
      membersTotal = page.total;
    } catch (e) {
      toasts.error(api.apiMessage(e));
    }
  }

  $effect(() => {
    void slug;
    loading = true;
    openId = null;
    mergePick = [];
    void loadList(false);
  });

  async function select(id: string) {
    openId = id;
    moveTarget = "";
    await loadMembers();
  }

  function toggleMerge(id: string) {
    mergePick = mergePick.includes(id) ? mergePick.filter((x) => x !== id) : [...mergePick, id];
  }

  function togglePick(fn: string) {
    const next = new Set(picked);
    if (next.has(fn)) next.delete(fn); else next.add(fn);
    picked = next;
  }

  const refs = (): TrackletRef[] =>
    members.filter((m) => picked.has(m.filename)).map((m) => ({
      video_stem: m.video_stem, scene_idx: m.scene_idx, tracklet_id: m.tracklet_id,
    }));

  /** Run a request that may be refused with "these two share a frame": ask, then force. */
  async function withConflict<T>(run: (force: boolean) => Promise<T>, what: string): Promise<T | null> {
    busy = true;
    try {
      try {
        return await run(false);
      } catch (e) {
        const n = api.conflictCount(e);
        if (n > 0 && confirm(`${api.apiMessage(e)}\n\n${what} anyway?`)) return await run(true);
        if (n === 0) toasts.error(api.apiMessage(e));
        return null;
      }
    } catch (e) {
      toasts.error(api.apiMessage(e));
      return null;
    } finally {
      busy = false;
    }
  }

  async function saveName() {
    if (!open) return;
    busy = true;
    try {
      await api.renameCluster(slug, open.id, nameDraft);
      toasts.success("Renamed");
      editing = false;
      await loadList();
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      busy = false;
    }
  }

  async function merge() {
    if (mergePick.length < 2) return;
    const ids = [...mergePick];
    const r = await withConflict(
      (force) => api.mergeClusters(slug, ids, { name: mergeName.trim() || undefined, force }),
      "Merge",
    );
    if (r) {
      toasts.success(`Merged ${ids.length} clusters into ${r.name}`);
      mergePick = [];
      mergeName = "";
      openId = r.id;
      await loadList();
    }
  }

  async function moveSelected() {
    const tr = refs();
    if (tr.length === 0 || !moveTarget) return;
    let to: string | undefined;
    let newName: string | undefined;
    if (moveTarget === "__new__") {
      newName = prompt("Name for the new cluster:")?.trim();
      if (!newName) return;
    } else {
      to = moveTarget;
    }
    const call = inUnclustered
      ? async () => api.assignTracklets(slug, tr, { to, newName })
      : async (force: boolean) => api.moveTracklets(slug, tr, { to, newName, force });
    const r = await withConflict(call, "Move");
    if (r) {
      toasts.success(`${tr.length} tracklet${tr.length === 1 ? "" : "s"} → ${r.name}`);
      moveTarget = "";
      await loadList();
    }
  }

  async function dissolve() {
    if (!open) return;
    if (!confirm(`Dissolve "${open.name}"? Its ${open.members} tracklets become unclustered; no crop is deleted.`)) return;
    busy = true;
    try {
      await api.dissolveCluster(slug, open.id);
      openId = null;
      await loadList(false);
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      busy = false;
    }
  }

  async function deleteSelected() {
    const names = [...picked];
    if (names.length === 0) return;
    if (!confirm(`Delete ${names.length} crop file${names.length === 1 ? "" : "s"} from disk? This cannot be undone.`)) return;
    busy = true;
    try {
      const r = await api.bulkDeleteDetections(slug, names);
      toasts.success(`Deleted ${r.deleted}`);
      await loadList();
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      busy = false;
    }
  }

  async function undoLast() {
    busy = true;
    try {
      const r = await api.undoClusters(slug);
      toasts.success(`Undone: ${r.label}`
        + (r.dropped ? ` (${r.dropped} tracklets could not be restored)` : ""));
      await loadList();
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      busy = false;
    }
  }

  async function syncFolders() {
    busy = true;
    try {
      const r = await api.syncClusterFiles(slug);
      toasts.success(`output/discovered updated: +${r.added} −${r.removed}`);
    } catch (e) {
      toasts.error(api.apiMessage(e));
    } finally {
      busy = false;
    }
  }

  const moveChoices = $derived(clusters.filter((c) => c.id !== openId));
</script>

{#if loading}
  <p class="p-6 text-sm text-slate-400">Loading clusters…</p>
{:else if clusters.length === 0 && unclustered === 0 && !undoable}
  <div class="p-6 text-sm text-slate-400 max-w-xl">
    Nothing discovered yet. Unmatched people are grouped by
    <code class="text-slate-300">neme-anima project cluster &lt;project folder&gt;</code>
    (after Extract); the clusters then appear here to rename and merge.
  </div>
{:else}
  {#if problems.length > 0}
    <div class="mx-3 mt-3 p-2 rounded border border-amber-700/60 bg-amber-950/40 text-xs text-amber-200">
      {#each problems as p (p)}<div>{p}</div>{/each}
    </div>
  {/if}
  <div class="flex gap-3 p-3 items-start">
    <!-- LEFT: cluster list -->
    <aside class="w-72 shrink-0 flex flex-col gap-2">
      <div class="flex items-center gap-2 text-[11px] text-slate-400">
        <span>{clusters.length} clusters</span>
        <button
          type="button" class="ml-auto underline hover:text-slate-200 disabled:opacity-40"
          disabled={busy || !undoable} onclick={undoLast}
          title={undoable ? `Undo the last cluster ${undoable.label} (${undoable.steps} step(s) kept). Deleted crop files do not come back.` : "Nothing to undo"}
        >Undo{undoable ? ` ${undoable.label}` : ""}</button>
        <button
          type="button" class="underline hover:text-slate-200" disabled={busy}
          onclick={syncFolders}
          title="Recreate the output/discovered folders from the clusters"
        >Update folders</button>
      </div>

      {#if mergePick.length >= 2}
        <div class="p-2 rounded border border-accent-500/50 bg-accent-500/10 flex flex-col gap-1.5">
          <div class="text-xs text-slate-200">
            Merge {mergePick.length} clusters into
            <b>{clusters.find((c) => c.id === mergePick[0])?.name}</b>
          </div>
          <input
            class="px-2 py-1 rounded bg-ink-900 border border-ink-700 text-xs text-slate-100"
            placeholder="New name (optional)" maxlength="64" bind:value={mergeName}
          />
          <div class="flex gap-2">
            <button type="button" disabled={busy} onclick={merge}
              class="px-2 py-1 rounded bg-accent-500 hover:bg-accent-400 text-white text-xs">Merge</button>
            <button type="button" onclick={() => (mergePick = [])}
              class="px-2 py-1 rounded bg-ink-800 text-slate-300 text-xs">Clear</button>
          </div>
        </div>
      {/if}

      <ul class="flex flex-col gap-1 max-h-[70vh] overflow-y-auto pr-1">
        {#each clusters as c (c.id)}
          <li
            class="flex items-center gap-2 p-1.5 rounded-lg border cursor-pointer {openId === c.id
              ? 'border-accent-400 bg-accent-500/10' : 'border-ink-700 hover:border-ink-500'}"
          >
            <input
              type="checkbox" checked={mergePick.includes(c.id)}
              onchange={() => toggleMerge(c.id)}
              aria-label="Select {c.name} for merging"
              title="Tick two or more clusters to merge them (the first ticked survives)"
            />
            <button type="button" class="flex items-center gap-2 min-w-0 flex-1 text-left"
              onclick={() => select(c.id)}>
              {#if c.cover}
                <img src={api.detectionThumbUrl(slug, c.cover, 96)} alt="" loading="lazy"
                  class="w-10 h-12 object-cover rounded bg-black" />
              {:else}
                <div class="w-10 h-12 rounded bg-ink-800"></div>
              {/if}
              <div class="min-w-0">
                <div class="text-xs text-slate-100 truncate">{c.name}</div>
                <div class="text-[10px] text-slate-400">
                  {c.members} tracklet{c.members === 1 ? "" : "s"} · {c.episodes} ep
                  {#if c.edited}<span class="text-emerald-300"> · edited</span>{/if}
                </div>
              </div>
            </button>
          </li>
        {/each}
        {#if unclustered > 0}
          <li>
            <button type="button" onclick={() => select(UNCLUSTERED)}
              class="w-full text-left p-2 rounded-lg border text-xs {inUnclustered
                ? 'border-accent-400 bg-accent-500/10 text-slate-100'
                : 'border-ink-700 text-slate-400 hover:border-ink-500'}">
              Not clustered <span class="text-slate-500">· {unclustered}</span>
              <div class="text-[10px] text-slate-500">seen too rarely, or not clustered yet</div>
            </button>
          </li>
        {/if}
      </ul>
    </aside>

    <!-- RIGHT: members -->
    <section class="flex-1 min-w-0 flex flex-col gap-2">
      <div class="flex flex-wrap items-center gap-2">
        {#if inUnclustered}
          <h3 class="text-sm font-medium text-slate-100">Not clustered</h3>
        {:else if open}
          {#if editing}
            <input
              class="px-2 py-1 rounded bg-ink-900 border border-accent-500 text-sm text-slate-100"
              maxlength="64" bind:value={nameDraft}
              onkeydown={(e) => { if (e.key === "Enter") void saveName(); if (e.key === "Escape") editing = false; }}
            />
            <button type="button" disabled={busy} onclick={saveName}
              class="px-2 py-1 rounded bg-accent-500 text-white text-xs">Save</button>
            <button type="button" onclick={() => (editing = false)}
              class="px-2 py-1 rounded bg-ink-800 text-slate-300 text-xs">Cancel</button>
          {:else}
            <h3 class="text-sm font-medium text-slate-100">{open.name}</h3>
            <span class="text-[11px] text-slate-500">{open.id}</span>
            <button type="button"
              onclick={() => { nameDraft = open.name; editing = true; }}
              class="px-2 py-0.5 rounded bg-ink-800 hover:bg-ink-700 text-slate-200 text-xs">Rename</button>
            <button type="button" disabled={busy} onclick={dissolve}
              class="px-2 py-0.5 rounded bg-ink-800 hover:bg-ink-700 text-slate-300 text-xs"
              title="Release its tracklets; nothing is deleted">Dissolve</button>
          {/if}
        {/if}
        <span class="text-[11px] text-slate-500">{membersTotal} crop{membersTotal === 1 ? "" : "s"}</span>

        {#if picked.size > 0}
          <span class="ml-auto text-xs text-slate-300">{picked.size} selected</span>
          <select bind:value={moveTarget}
            class="px-1.5 py-1 rounded bg-ink-900 border border-ink-700 text-xs text-slate-200"
            aria-label="Move selected tracklets to">
            <option value="">{inUnclustered ? "Put into…" : "Move to…"}</option>
            {#each moveChoices as c (c.id)}<option value={c.id}>{c.name}</option>{/each}
            <option value="__new__">New cluster…</option>
          </select>
          <button type="button" disabled={busy || !moveTarget} onclick={moveSelected}
            class="px-2 py-1 rounded bg-accent-500 disabled:opacity-40 text-white text-xs">Apply</button>
          <button type="button" disabled={busy} onclick={deleteSelected}
            class="px-2 py-1 rounded bg-rose-700/80 hover:bg-rose-600 text-white text-xs">Delete crops</button>
          <button type="button" onclick={() => (picked = new Set())}
            class="px-2 py-1 rounded bg-ink-800 text-slate-300 text-xs">Clear</button>
        {/if}
      </div>

      <div class="grid gap-2" style="grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));">
        {#each members as m (m.filename)}
          <DetectionTile
            {slug} item={m} selected={picked.has(m.filename)}
            onselect={() => togglePick(m.filename)}
            onfullframe={() => (fullFrame = m.filename)}
          />
        {/each}
      </div>
      {#if membersTotal > members.length}
        <p class="text-[11px] text-slate-500">Showing the first {members.length} of {membersTotal}.</p>
      {/if}
    </section>
  </div>
{/if}

{#if fullFrame}
  <FullFrameModal {slug} filename={fullFrame} onclose={() => (fullFrame = null)} />
{/if}
