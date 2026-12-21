import type { CardInfo, Pack, Pull, SearchHit } from "./types";

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${method} ${url}: ${r.status} ${await r.text()}`);
  return r.json() as Promise<T>;
}

const infoCache = new Map<string, CardInfo>();

export const api = {
  latestPack: () => req<Pack | null>("GET", "/api/packs/latest"),
  newPack: () => req<Pack>("POST", "/api/packs"),
  finishPack: (id: number, total_usd: number) => req<Pack>("POST", `/api/packs/${id}/finish`, { total_usd }),
  addPull: (packId: number, p: { card_id: string; variant: string | null; confidence: number | null; scan_id: string | null }) =>
    req<Pull>("POST", `/api/packs/${packId}/pulls`, p),
  editPull: (id: number, p: { card_id?: string; variant?: string | null; variant_by_user?: boolean }) =>
    req<Pull>("PATCH", `/api/pulls/${id}`, p),
  deletePull: (id: number) => req<{ ok: boolean }>("DELETE", `/api/pulls/${id}`),
  search: (q: string) => req<SearchHit[]>("GET", `/api/search?q=${encodeURIComponent(q)}&limit=40`),

  /** Card summary from the local cache; `refresh` re-fetches prices older than a day. */
  async card(id: string, refresh = false): Promise<CardInfo> {
    const hit = infoCache.get(id);
    if (hit && !refresh) return hit;
    const info = await req<CardInfo>("GET", `/api/cards/${id}/info${refresh ? "?refresh=true" : ""}`);
    infoCache.set(id, info);
    return info;
  },
  remember(info: CardInfo) { infoCache.set(info.id, info); },
};
