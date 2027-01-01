<script lang="ts">
  import { projectsStore } from "$lib/stores/projects.svelte";
  import { focusTrap } from "$lib/actions/focusTrap";
  import { apiMessage } from "$lib/api";

  type Props = { onclose: () => void };
  const { onclose }: Props = $props();

  let name = $state("");
  let folder = $state("");
  let creating = $state(false);
  let error = $state<string | null>(null);
  let folderTouched = $state(false);
  /** "new" creates a project; "open" adds a folder that already holds a project.json. */
  let mode = $state<"new" | "open">("new");

  $effect(() => {
    // Default the folder to ~/neme-projects/<slug> until the user types one.
    if (mode === "new" && name && !folderTouched) {
      const slug = name.toLowerCase().replace(/\s+/g, "-").replace(/[^a-z0-9-]/g, "");
      folder = `~/neme-projects/${slug}`;
    }
  });

  const ready = $derived(mode === "open" ? !!folder : !!name && !!folder);

  async function create() {
    if (!ready) return;
    creating = true;
    error = null;
    try {
      if (mode === "open") await projectsStore.register(folder);
      else await projectsStore.create(name, folder);
      onclose();
    } catch (e) {
      error = apiMessage(e);
    } finally {
      creating = false;
    }
  }
</script>

<div
  class="fixed inset-0 bg-black/60 z-40 flex items-center justify-center"
  role="dialog"
  tabindex="-1"
  onmousedown={(e) => { if (e.target === e.currentTarget) onclose(); }}
  onkeydown={(e) => { if (e.key === 'Escape') onclose(); }}
>
  <div
    class="bg-ink-900 border border-ink-700 rounded-xl p-5 max-w-md w-full mx-4 shadow-2xl"
    role="document"
    use:focusTrap={{ onEscape: onclose }}
  >
    <div class="flex items-center gap-2 mb-4" role="tablist">
      <button type="button" role="tab" aria-selected={mode === "new"}
        onclick={() => { mode = "new"; error = null; }}
        class="text-lg font-semibold {mode === 'new' ? 'text-slate-100' : 'text-slate-500 hover:text-slate-300'}">New project</button>
      <span class="text-slate-600">/</span>
      <button type="button" role="tab" aria-selected={mode === "open"}
        onclick={() => { mode = "open"; error = null; folder = ""; folderTouched = true; }}
        class="text-lg font-semibold {mode === 'open' ? 'text-slate-100' : 'text-slate-500 hover:text-slate-300'}">Open existing</button>
    </div>
    <div class="space-y-3">
      {#if mode === "new"}
      <label class="block">
        <span class="text-[10px] uppercase text-slate-500 tracking-wide">Name</span>
        <input
          bind:value={name}
          autofocus
          class="w-full mt-1 px-3 py-2 bg-ink-950 border border-ink-700 rounded text-sm focus:outline-none focus:border-accent-500"
          placeholder="megumin"
        />
      </label>
      {:else}
        <p class="text-xs text-slate-400">
          Enter the folder that contains <code>project.json</code> (a project made with the command
          line, or one you moved).
        </p>
      {/if}
      <label class="block">
        <span class="text-[10px] uppercase text-slate-500 tracking-wide">Folder</span>
        <input
          bind:value={folder}
          oninput={() => (folderTouched = true)}
          class="w-full mt-1 px-3 py-2 bg-ink-950 border border-ink-700 rounded text-sm font-mono focus:outline-none focus:border-accent-500"
          placeholder="~/neme-projects/megumin"
        />
      </label>
    </div>
    {#if error}<p class="text-red-400 text-xs mt-3">{error}</p>{/if}
    <div class="flex justify-end gap-2 mt-5">
      <button type="button" onclick={onclose} class="px-4 py-2 text-xs rounded bg-ink-800 hover:bg-ink-700 text-slate-300">Cancel</button>
      <button
        type="button"
        onclick={create}
        disabled={!ready || creating}
        class="px-4 py-2 text-xs rounded gradient-accent text-white btn-disabled"
      >{creating ? (mode === "open" ? "Opening…" : "Creating…") : mode === "open" ? "Open" : "Create"}</button>
    </div>
  </div>
</div>
