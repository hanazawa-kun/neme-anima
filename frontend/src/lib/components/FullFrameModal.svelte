<script lang="ts">
  import * as api from "$lib/api";
  import { focusTrap } from "$lib/actions/focusTrap";
  import type { DetectionDetail } from "$lib/types";

  type Props = { slug: string; filename: string; onclose: () => void };
  const { slug, filename, onclose }: Props = $props();

  let detail = $state<DetectionDetail | null>(null);
  let error = $state<string | null>(null);
  let imgFailed = $state(false);

  $effect(() => {
    const fn = filename;
    detail = null;
    error = null;
    imgFailed = false;
    api.getDetection(slug, fn).then(
      (d) => { if (fn === filename) detail = d; },
      (e) => { error = api.apiMessage(e); },
    );
  });

  function clock(sec: number): string {
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = (sec % 60).toFixed(1).padStart(4, "0");
    return `${h}:${String(m).padStart(2, "0")}:${s}`;
  }

  const size = $derived(detail?.full_frame.size ?? null);
  const label = (s: string) => (s === "unmatched" ? "discovered / unmatched" : s);

  function onKey(e: KeyboardEvent) {
    if (e.key === "Escape") {
      e.stopImmediatePropagation(); // the full-size modal underneath must stay open
      onclose();
    }
  }
</script>

<svelte:window onkeydowncapture={onKey} />

<div
  class="fixed inset-0 z-[60] bg-ink-950/90 backdrop-blur-sm flex items-center justify-center p-4"
  role="presentation"
  onclick={onclose}
>
  <div
    role="dialog"
    aria-modal="true"
    aria-label="Full source frame"
    tabindex="-1"
    use:focusTrap={{ onEscape: onclose }}
    class="max-w-[95vw] max-h-[95vh] bg-ink-900 border border-ink-700 rounded-xl p-3 flex flex-col gap-2"
    onclick={(e) => e.stopPropagation()}
    onkeydown={(e) => e.stopPropagation()}
  >
    <div class="flex items-start justify-between gap-4 text-xs text-slate-300">
      <div class="min-w-0">
        {#if detail}
          <div class="font-medium text-slate-100 truncate">
            {detail.video_stem} · frame {detail.frame_no} · {clock(detail.timestamp_seconds)}
          </div>
          <div class="text-slate-400">
            {label(detail.status)}{detail.character_slug ? ` · ${detail.character_slug}` : ""}{detail.cluster_id ? ` · ${detail.cluster_id}` : ""}
            · {detail.siblings.length} crop{detail.siblings.length === 1 ? "" : "s"} from this frame
          </div>
        {:else if error}
          <div class="text-rose-300">{error}</div>
        {:else}
          <div class="text-slate-400">Loading…</div>
        {/if}
      </div>
      <button
        type="button"
        class="shrink-0 px-2 py-1 rounded bg-ink-800 hover:bg-ink-700 text-slate-200"
        onclick={onclose}
        aria-label="Close full frame"
      >Close (Esc)</button>
    </div>

    {#if detail && size && !imgFailed}
      <div class="relative overflow-auto">
        <svg
          viewBox="0 0 {size[0]} {size[1]}"
          class="max-h-[80vh] max-w-[92vw] w-auto h-auto block"
          role="img"
          aria-label="Source frame with the crop outlined"
        >
          <image
            href={api.fullFrameUrl(slug, filename)}
            width={size[0]}
            height={size[1]}
            onerror={() => (imgFailed = true)}
          />
          {#each detail.siblings.filter((s) => s.filename !== filename) as s (s.filename)}
            <rect
              x={s.bbox[0]} y={s.bbox[1]}
              width={s.bbox[2] - s.bbox[0]} height={s.bbox[3] - s.bbox[1]}
              fill="none" stroke="#94a3b8" stroke-width={Math.max(2, size[0] / 500)}
              stroke-dasharray="8 6" opacity="0.8"
            />
          {/each}
          <rect
            x={detail.bbox[0]} y={detail.bbox[1]}
            width={detail.bbox[2] - detail.bbox[0]} height={detail.bbox[3] - detail.bbox[1]}
            fill="none" stroke="#34d399" stroke-width={Math.max(3, size[0] / 350)}
          />
        </svg>
      </div>
      <div class="text-[11px] text-slate-500">
        Green: this crop. Dashed grey: other crops cut from the same frame.
      </div>
    {:else if detail}
      <div class="p-6 text-sm text-amber-200 max-w-xl">
        {imgFailed
          ? "The full frame file could not be loaded."
          : "No full frame was saved for this crop. Full frames are written during Extract unless output.full_frames is off (default: selected); extract this episode again to get them."}
      </div>
    {/if}
  </div>
</div>
