<script lang="ts">
  import * as api from "$lib/api";

  type Item = {
    filename: string;
    video_stem: string;
    frame_no: number;
    edge_sharpness: number;
    quality?: string;
    has_full_frame: boolean;
  };
  type Props = {
    slug: string;
    item: Item;
    selected: boolean;
    onselect: () => void;
    onfullframe: () => void;
    showQuality?: boolean;
  };
  const { slug, item, selected, onselect, onfullframe, showQuality = false }: Props = $props();
</script>

<div
  class="group relative rounded-lg overflow-hidden border bg-ink-900 {selected
    ? 'border-accent-400 ring-2 ring-accent-400/60'
    : 'border-ink-700 hover:border-ink-500'}"
>
  <button
    type="button"
    class="block w-full aspect-[3/4] bg-black"
    onclick={onselect}
    aria-pressed={selected}
    aria-label="Select {item.filename}"
  >
    <img
      src={api.detectionThumbUrl(slug, item.filename)}
      alt={item.filename}
      loading="lazy"
      class="w-full h-full object-contain"
    />
  </button>
  <div class="px-1.5 py-1 text-[10px] leading-tight text-slate-400">
    <div class="truncate" title={item.filename}>{item.video_stem} · f{item.frame_no}</div>
    <div class="flex items-center justify-between gap-1">
      <span title="edge sharpness (Laplacian variance of the crop's edges)">
        sharp {Math.round(item.edge_sharpness)}
      </span>
      {#if showQuality && item.quality}
        <span class="truncate text-amber-300" title={item.quality}>{item.quality}</span>
      {/if}
    </div>
  </div>
  <button
    type="button"
    onclick={onfullframe}
    class="absolute top-1 right-1 px-1.5 py-0.5 rounded bg-black/70 text-[10px] text-slate-200
      opacity-0 group-hover:opacity-100 focus:opacity-100 hover:bg-black"
    title={item.has_full_frame ? "Show the full source frame" : "Full frame not saved for this crop"}
  >Full frame</button>
</div>
