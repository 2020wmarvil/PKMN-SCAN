// Formatting and small view helpers, ported from mockups/common.js and e-base.js.
import type { CardInfo, Trend } from "./types";

export const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
export const esc = (s: unknown) => String(s ?? "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

export const VARIANT_LABEL: Record<string, string> = {
  normal: "Normal",
  "reverse-holofoil": "Reverse Holo",
  holofoil: "Holo",
  "1st-edition": "1st Edition",
  "1st-edition-holofoil": "1st Edition Holo",
};
export const variantLabel = (v: string | null) => (v ? VARIANT_LABEL[v] || v : "n/a");

const TYPE_COLOR: Record<string, string> = {
  Grass: "#5fbd58", Fire: "#f2803a", Water: "#4a9be8", Lightning: "#f5d33d",
  Psychic: "#b56ad6", Fighting: "#c4673d", Darkness: "#4b4d5c", Metal: "#9aa4ad",
  Dragon: "#b39a3a", Colorless: "#d8d8d0", Fairy: "#e98bc4",
};

export const TIPS = {
  total: "Sum of TCGplayer market prices for every card in this pack, using each card's variant.",
  count: "Cards scanned so far. A modern booster has 10.",
  best: "Most valuable card in this pack.",
  rest: "Pack value without the best pull. Shows how much the rest of the pack is worth.",
  conf: "Average match confidence across the pack.",
  match: "How sure the scanner is that this is the right card.\nUnder 90% is flagged red: double-check it, and use replace if it's wrong.",
  trend: "Direction over the last 30 days, from Cardmarket (EU) average sale prices.\nHidden for cards under $1, where a few cents look like huge swings.",
  variant: "Not detected yet: guessed from which variants exist and the card's place in the pack.\nClick a variant on the card panel to change it.",
};

export const variantsOf = (c: CardInfo) => Object.keys(c.price.variants);
export const usd = (c: CardInfo, v: string | null) => (v ? c.price.variants[v]?.market ?? null : null);

export function fmtUSD(v: number | null | undefined, { dash = "no price" } = {}) {
  if (v == null) return dash;
  return v >= 1000 ? "$" + v.toLocaleString("en-US", { maximumFractionDigits: 0 }) : "$" + v.toFixed(2);
}
export const fmtPct = (p: number) => `${p > 0 ? "+" : ""}${p.toFixed(1)}%`;

export const cardNumber = (c: CardInfo) => (c.set_total ? `${c.number}/${String(c.set_total).padStart(3, "0")}` : c.number);

/** Trend is noise on penny cards, so only show it at $1+. */
export function trendFor(c: CardInfo, v: string | null): Trend | null {
  const p = v ? c.price.variants[v] : null;
  return p && p.show_trend ? p.trend : null;
}

export function priceTip(c: CardInfo, v: string | null) {
  const p = v ? c.price.variants[v] : null;
  const lines: string[] = [];
  if (p) {
    lines.push(`TCGplayer · ${variantLabel(v)}`);
    lines.push(`market  ${fmtUSD(p.market)}`);
    lines.push(`low ${fmtUSD(p.low)} · mid ${fmtUSD(p.mid)} · high ${fmtUSD(p.high)}`);
  } else lines.push("No TCGplayer price listed for this card yet.");
  if (c.price.updated) lines.push(`Prices updated ${c.price.updated.slice(0, 10)}`);
  return lines.join("\n");
}

export function trendTip(c: CardInfo, v: string | null) {
  const t = v ? c.price.variants[v]?.trend : null;
  if (!t) return "No Cardmarket history for this card.";
  const [a30, a7, a1] = t.points_eur;
  const p = usd(c, v);
  return `Cardmarket average sale price (EUR)\n30 days  €${a30.toFixed(2)}\n 7 days  €${a7.toFixed(2)}\n 1 day   €${a1.toFixed(2)}` +
    (p != null && p < 1 ? "\n\nHidden in the list: under $1 the % swings are noise." : "");
}

export function variantBadge(v: string | null) {
  if (!v) return `<span class="badge none" data-tip="No variant priced yet">n/a</span>`;
  const cls = v === "reverse-holofoil" ? "rh" : v === "holofoil" ? "holo" : "";
  return `<span class="badge ${cls}" data-tip="${esc(TIPS.variant)}">${esc(variantLabel(v))}</span>`;
}

export function sparkline(pts: number[], { w = 120, h = 32, stroke = "currentColor" } = {}) {
  const min = Math.min(...pts), max = Math.max(...pts), pad = 4, span = max - min || 1;
  const xy = pts.map((v, i) => [pad + (i * (w - 2 * pad)) / (pts.length - 1), h - pad - ((v - min) / span) * (h - 2 * pad)]);
  const d = xy.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
  const dots = xy.map((p) => `<circle cx="${p[0]}" cy="${p[1]}" r="2.5" fill="${stroke}"/>`).join("");
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><path d="${d}" fill="none" stroke="${stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>${dots}</svg>`;
}

export function energyDots(types: string[] | undefined, size = 14) {
  return (types || [])
    .map((t) => `<span title="${esc(t)}" style="display:inline-block;width:${size}px;height:${size}px;border-radius:50%;background:${TYPE_COLOR[t] || "#999"};box-shadow:inset 0 0 0 1px rgba(0,0,0,.25);vertical-align:middle;margin-right:2px"></span>`)
    .join("");
}

/** Facts for the card panel as [label, html] pairs. */
export function metaFacts(c: CardInfo): [string, string][] {
  const d = c.details, f: [string, string][] = [];
  if (d.illustrator) f.push(["Illustrator", esc(d.illustrator)]);
  if (d.hp) f.push(["HP", String(d.hp)]);
  if (d.types) f.push(["Type", energyDots(d.types) + " " + esc(d.types.join(", "))]);
  if (d.stage) f.push(["Stage", esc(d.stage + (d.evolveFrom ? ` (from ${d.evolveFrom})` : ""))]);
  if (d.trainerType) f.push(["Trainer", esc(d.trainerType)]);
  if (d.energyType) f.push(["Energy", esc(d.energyType)]);
  if (d.weaknesses?.length) f.push(["Weakness", d.weaknesses.map((w) => `${energyDots([w.type], 11)}${esc(w.value || "")}`).join(" ")]);
  if (d.retreat != null) f.push(["Retreat", energyDots(Array(d.retreat).fill("Colorless"), 11) || "0"]);
  if (d.regulationMark) f.push(["Reg. mark", esc(d.regulationMark)]);
  if (d.dexId?.length) f.push(["Pokédex", "#" + d.dexId.join(", #")]);
  return f;
}

export function attacksHTML(c: CardInfo) {
  const d = c.details, parts: string[] = [];
  for (const a of d.abilities || [])
    parts.push(`<div class="atk"><div class="atk-h"><span class="atk-ability">${esc(a.type || "Ability")}</span> <b>${esc(a.name)}</b></div>${a.effect ? `<div class="atk-t">${esc(a.effect)}</div>` : ""}</div>`);
  for (const a of d.attacks || [])
    parts.push(`<div class="atk"><div class="atk-h">${energyDots(a.cost, 12)} <b>${esc(a.name)}</b><span class="atk-d">${esc(a.damage ?? "")}</span></div>${a.effect ? `<div class="atk-t">${esc(a.effect)}</div>` : ""}</div>`);
  if (d.effect) parts.push(`<div class="atk"><div class="atk-t">${esc(d.effect)}</div></div>`);
  return parts.join("");
}
