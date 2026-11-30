// The pack being opened: its pulls (saved on the server) with card details.
import { api } from "./api";
import { usd } from "./format";
import type { CardInfo, Match, Pack, Pull } from "./types";
import { guessVariant } from "./variant";

export interface Item {
  pull: Pull;
  card: CardInfo;
  match?: Match; // scanner result, for this session only (not stored)
}

export class PackState {
  pack: Pack | null = null;
  items: Item[] = [];
  constructor(private changed: (added?: Item) => void) {}

  /** Resume the latest unfinished pack, or start one. */
  async load() {
    let p = await api.latestPack();
    if (!p || p.finished_at) p = await api.newPack();
    this.pack = p;
    this.items = await Promise.all(p.pulls.map(async (pull) => ({ pull, card: await api.card(pull.card_id) })));
    this.changed();
  }

  async newPack() {
    if (this.pack && this.items.length && !this.pack.finished_at) await this.finish();
    this.pack = await api.newPack();
    this.items = [];
    this.changed();
  }

  async finish() {
    if (!this.pack) return;
    this.pack = await api.finishPack(this.pack.id, this.total());
  }

  async addFromMatch(match: Match, scanId: string | null): Promise<Item> {
    const card = match.card ?? (await api.card(match.card_id));
    api.remember(card);
    const slot = this.items.length;
    const pull = await api.addPull(this.pack!.id, {
      card_id: card.id,
      variant: guessVariant(card, slot),
      confidence: match.confidence,
      scan_id: scanId,
    });
    const it: Item = { pull, card, match };
    this.items.push(it);
    this.changed(it);
    return it;
  }

  /** Replace a wrong card. The variant is re-guessed unless the user picked it. */
  async replace(it: Item, cardId: string) {
    const card = await api.card(cardId);
    const edit: Parameters<typeof api.editPull>[1] = { card_id: card.id };
    if (!it.pull.variant_set_by_user) Object.assign(edit, { variant: guessVariant(card, it.pull.slot), variant_by_user: false });
    else if (it.pull.variant && !card.price.variants[it.pull.variant]) Object.assign(edit, { variant: guessVariant(card, it.pull.slot), variant_by_user: false });
    it.pull = await api.editPull(it.pull.id, edit);
    it.card = card;
    it.match = undefined;
    this.changed();
  }

  async setVariant(it: Item, v: string) {
    it.pull = { ...it.pull, variant: v, variant_set_by_user: 1 };
    this.changed();
    it.pull = await api.editPull(it.pull.id, { variant: v });
  }

  async remove(it: Item) {
    await api.deletePull(it.pull.id);
    this.items = this.items.filter((x) => x !== it);
    this.items.forEach((x, i) => (x.pull.slot = i));
    this.changed();
  }

  /** Refresh a card's prices in the background (cached ones may be a day old). */
  async refreshPrices(it: Item) {
    try {
      const fresh = await api.card(it.card.id, true);
      if (fresh.fetched_at !== it.card.fetched_at && it.card.id === fresh.id) { it.card = fresh; this.changed(); }
    } catch { /* offline: keep the cached prices */ }
  }

  /** Sets of the cards in this pack, for the scanner's reprint choice. */
  packSets(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const it of this.items) out[it.card.set_id] = (out[it.card.set_id] || 0) + 1;
    return out;
  }

  price(it: Item) { return usd(it.card, it.pull.variant); }
  total() { return this.items.reduce((t, it) => t + (this.price(it) || 0), 0); }

  stats() {
    const total = this.total();
    const best = [...this.items].sort((a, b) => (this.price(b) || 0) - (this.price(a) || 0))[0] ?? null;
    const bestV = best ? this.price(best) || 0 : 0;
    const confs = this.items.map((i) => i.pull.confidence).filter((c): c is number => c != null);
    const n = this.items.length;
    return {
      total, best, bestV, n,
      rest: total - bestV,
      avgConf: confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null,
      bestShare: total ? bestV / total : 0,
    };
  }
}
