import * as api from "$lib/api";
import type { DetectionsSummary } from "$lib/types";

/** Counts per Frames-tab category (matched / discovered / low quality), kept per project. */
class DetectionsStore {
  summary = $state<DetectionsSummary | null>(null);
  slug = $state<string | null>(null);
  error = $state<string | null>(null);
  #token = 0;

  async refresh(slug: string) {
    const token = ++this.#token;
    if (slug !== this.slug) {
      this.summary = null;
      this.slug = slug;
    }
    try {
      const s = await api.detectionsSummary(slug);
      if (token === this.#token) {
        this.summary = s;
        this.error = null;
      }
    } catch (e) {
      if (token === this.#token) this.error = api.apiMessage(e);
    }
  }

  clear() {
    this.#token++;
    this.summary = null;
    this.slug = null;
  }
}

export const detectionsStore = new DetectionsStore();
