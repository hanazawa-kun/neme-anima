<script lang="ts">
  import { detectionsStore } from "$lib/stores/detections.svelte";
  import { viewStore } from "$lib/stores/view.svelte";
  import type { FramesCategory } from "$lib/types";

  const s = $derived(detectionsStore.summary);
  const tabs: { id: FramesCategory; label: string; hint: string }[] = [
    { id: "matched", label: "Matched", hint: "Crops routed to one of your reference characters" },
    { id: "discovered", label: "Discovered", hint: "Unmatched people, grouped into clusters you can rename and merge" },
    { id: "low_quality", label: "Low quality", hint: "Crops the quality gate set aside for review" },
  ];
  function count(id: FramesCategory): number | null {
    if (!s) return null;
    if (id === "matched") return s.counts.matched;
    if (id === "discovered") return s.clusters;
    return s.counts.low_quality;
  }
</script>

<div class="flex items-center gap-1" role="tablist" aria-label="Frame category">
  {#each tabs as t (t.id)}
    <button
      type="button"
      role="tab"
      aria-selected={viewStore.framesCategory === t.id}
      title={t.hint}
      onclick={() => (viewStore.framesCategory = t.id)}
      class="px-3 py-1 rounded-full text-xs border {viewStore.framesCategory === t.id
        ? 'bg-accent-500/20 border-accent-400 text-slate-100'
        : 'border-ink-700 text-slate-400 hover:text-slate-200 hover:border-ink-500'}"
    >
      {t.label}
      {#if count(t.id) !== null}<span class="ml-1 text-slate-400">{count(t.id)}</span>{/if}
    </button>
  {/each}
</div>
