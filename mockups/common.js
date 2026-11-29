// Shared helpers for the UI mockups. Fake scanning, real TCGdex data.

const VARIANT_LABEL = {
  normal: "Normal",
  "reverse-holofoil": "Reverse Holo",
  holofoil: "Holo",
  "1st-edition": "1st Edition",
};

const TYPE_COLOR = {
  Grass: "#5fbd58", Fire: "#f2803a", Water: "#4a9be8", Lightning: "#f5d33d",
  Psychic: "#b56ad6", Fighting: "#c4673d", Darkness: "#4b4d5c", Metal: "#9aa4ad",
  Dragon: "#b39a3a", Colorless: "#d8d8d0", Fairy: "#e98bc4",
};

// Fake confidences so the mockups show a realistic spread.
const MOCK_CONF = { "me06-055": 0.874, "me06-101": 0.931, "me06-074": 0.958 };

const cardImg = (card, size = "high") => `${card.image}/${size}.webp`;
const setInfo = () => window.MOCK_SET;
const cardNumber = (card) => `${card.localId}/${String(setInfo().cardCount.official).padStart(3, "0")}`;

function variantsOf(card) {
  const tp = card.pricing?.tcgplayer || {};
  return Object.keys(tp).filter((k) => tp[k] && typeof tp[k] === "object");
}

function defaultVariant(card) {
  const vs = variantsOf(card);
  if (card.scannedVariant && vs.includes(card.scannedVariant)) return card.scannedVariant;
  return vs.includes("normal") ? "normal" : vs[0] || null;
}

function usd(card, variant) {
  return card.pricing?.tcgplayer?.[variant]?.marketPrice ?? null;
}

function fmtUSD(v, { dash = "no price" } = {}) {
  if (v == null) return dash;
  return v >= 1000
    ? "$" + v.toLocaleString("en-US", { maximumFractionDigits: 0 })
    : "$" + v.toFixed(2);
}

// Cardmarket only has averages: 30d, 7d, 1d. Holo/reverse use the "-holo" keys.
function trend(card, variant) {
  const cm = card.pricing?.cardmarket;
  if (!cm) return null;
  // Holo-only cards (ex, SIR...) keep their averages in the plain keys.
  const holoOnly = !variantsOf(card).includes("normal");
  const s = variant && variant !== "normal" && !holoOnly ? "-holo" : "";
  let pts = [cm["avg30" + s], cm["avg7" + s], cm["avg1" + s]];
  if (pts.some((x) => x == null)) pts = [cm.avg30, cm.avg7, cm.avg1];
  if (pts.some((x) => x == null)) return null;
  const pct = pts[0] ? ((pts[2] - pts[0]) / pts[0]) * 100 : 0;
  return { pts, pct };
}

function fmtPct(p) {
  if (p == null) return "n/a";
  const sign = p > 0 ? "+" : "";
  return `${sign}${p.toFixed(1)}%`;
}

function sparkline(pts, { w = 120, h = 32, stroke = "currentColor", dots = true, fill = null } = {}) {
  if (!pts) return `<svg width="${w}" height="${h}"></svg>`;
  const min = Math.min(...pts), max = Math.max(...pts);
  const pad = 4, span = max - min || 1;
  const xy = pts.map((v, i) => [
    pad + (i * (w - 2 * pad)) / (pts.length - 1),
    h - pad - ((v - min) / span) * (h - 2 * pad),
  ]);
  const d = xy.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
  const area = fill
    ? `<path d="${d} L${xy.at(-1)[0]} ${h} L${xy[0][0]} ${h} Z" fill="${fill}" stroke="none"/>`
    : "";
  const c = dots ? xy.map((p) => `<circle cx="${p[0]}" cy="${p[1]}" r="2.5" fill="${stroke}"/>`).join("") : "";
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${area}<path d="${d}" fill="none" stroke="${stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>${c}</svg>`;
}

function energyDots(types, size = 14) {
  return (types || [])
    .map((t) => `<span title="${t}" style="display:inline-block;width:${size}px;height:${size}px;border-radius:50%;background:${TYPE_COLOR[t] || "#999"};box-shadow:inset 0 0 0 1px rgba(0,0,0,.25);vertical-align:middle;margin-right:2px"></span>`)
    .join("");
}

// Metadata facts as [label, value] pairs. Pages decide how to lay them out.
function metaFacts(card) {
  const f = [];
  f.push(["Set", `${setInfo().name} (${setInfo().serie.name})`]);
  f.push(["Number", cardNumber(card)]);
  f.push(["Rarity", card.rarity]);
  if (card.illustrator) f.push(["Illustrator", card.illustrator]);
  if (card.hp) f.push(["HP", card.hp]);
  if (card.types) f.push(["Type", energyDots(card.types) + " " + card.types.join(", ")]);
  if (card.stage) f.push(["Stage", card.stage + (card.evolveFrom ? ` (from ${card.evolveFrom})` : "")]);
  if (card.trainerType) f.push(["Trainer", card.trainerType]);
  if (card.weaknesses?.length) f.push(["Weakness", card.weaknesses.map((w) => `${energyDots([w.type], 11)}${w.value || ""}`).join(" ")]);
  if (card.retreat != null) f.push(["Retreat", energyDots(Array(card.retreat).fill("Colorless"), 11) || "0"]);
  if (card.regulationMark) f.push(["Reg. mark", card.regulationMark]);
  if (card.dexId?.length) f.push(["Pokédex", "#" + card.dexId.join(", #")]);
  f.push(["Released", setInfo().releaseDate]);
  return f;
}

function attacksHTML(card) {
  const parts = [];
  for (const a of card.abilities || []) {
    parts.push(`<div class="atk"><div class="atk-h"><span class="atk-ability">${a.type || "Ability"}</span> <b>${a.name}</b></div>${a.effect ? `<div class="atk-t">${a.effect}</div>` : ""}</div>`);
  }
  for (const a of card.attacks || []) {
    parts.push(`<div class="atk"><div class="atk-h">${energyDots(a.cost, 12)} <b>${a.name}</b><span class="atk-d">${a.damage ?? ""}</span></div>${a.effect ? `<div class="atk-t">${a.effect}</div>` : ""}</div>`);
  }
  if (card.effect) parts.push(`<div class="atk"><div class="atk-t">${card.effect}</div></div>`);
  return parts.join("");
}

// Simple fake session: each "scan" pulls the next card of the mock pack.
function createSession(onChange) {
  const s = {
    items: [],
    cursor: 0,
    next() {
      if (s.cursor >= window.MOCK_PACK.length) return null;
      const card = window.MOCK_PACK[s.cursor++];
      const item = { card, variant: defaultVariant(card), conf: MOCK_CONF[card.id] ?? 0.97 + Math.random() * 0.028, at: new Date() };
      s.items.push(item);
      onChange?.(s, item);
      return item;
    },
    setVariant(item, v) { item.variant = v; onChange?.(s, null); },
    remove(item) { s.items = s.items.filter((x) => x !== item); onChange?.(s, null); },
    reset() { s.items = []; s.cursor = 0; onChange?.(s, null); },
    total() { return s.items.reduce((t, i) => t + (usd(i.card, i.variant) || 0), 0); },
    best() { return [...s.items].sort((a, b) => (usd(b.card, b.variant) || 0) - (usd(a.card, a.variant) || 0))[0]; },
    done() { return s.cursor >= window.MOCK_PACK.length; },
  };
  return s;
}

// Real webcam if allowed, otherwise the page keeps its placeholder.
async function startWebcam(video) {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
    video.srcObject = stream;
    await video.play();
    video.classList.add("live");
    return true;
  } catch (e) {
    console.warn("Webcam unavailable, using placeholder", e);
    return false;
  }
}

// Space = simulate a scan, on every mockup.
function bindSpace(fn) {
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && e.target === document.body) { e.preventDefault(); fn(); }
  });
  // ?demo=N pre-scans N cards, handy for screenshots.
  const n = +new URLSearchParams(location.search).get("demo") || 0;
  if (n) setTimeout(() => { for (let i = 0; i < n; i++) fn(); }, 0);
}

// ---- Ledger pieces shared by the C+D hybrids ----

const RARITY_COLOR = ["#ffb000", "#7bd88f", "#5bb4ff", "#d58bff", "#ff6b5b", "#9aa090"];

function packStats(session) {
  const total = session.total(), best = session.best();
  const bestV = best ? usd(best.card, best.variant) || 0 : 0;
  const n = session.items.length;
  return {
    total, best, bestV, n,
    rest: total - bestV,
    avgConf: n ? session.items.reduce((a, i) => a + i.conf, 0) / n : null,
    bestShare: total ? bestV / total : 0,
  };
}

// cols: subset of ["idx","thumb","name","no","rarity","variant","match","market","trend","share"]
function ledgerTable(session, selected, cols) {
  const total = session.total();
  const H = { idx: "#", thumb: "", name: "Card", no: "No.", rarity: "Rarity", variant: "Variant", match: "Match", market: "Market", trend: "30d", share: "Share" };
  const num = new Set(["match", "market", "trend"]);
  const head = `<tr>${cols.map((c) => `<th class="${num.has(c) ? "num" : ""}">${H[c]}</th>`).join("")}</tr>`;
  const body = session.items.map((it, i) => {
    const p = usd(it.card, it.variant), t = trend(it.card, it.variant);
    const share = total && p ? (p / total) * 100 : 0;
    const cell = {
      idx: `<td class="dim">${String(i + 1).padStart(2, "0")}</td>`,
      thumb: `<td class="th"><img src="${cardImg(it.card, "low")}" alt=""></td>`,
      name: `<td>${it.card.name}${it.variant === "reverse-holofoil" ? '<span class="rh">RH</span>' : ""}</td>`,
      no: `<td class="dim">${cardNumber(it.card)}</td>`,
      rarity: `<td class="dim">${it.card.rarity}</td>`,
      variant: `<td class="dim">${VARIANT_LABEL[it.variant] || "-"}</td>`,
      match: `<td class="num ${it.conf < 0.9 ? "down" : ""}">${(it.conf * 100).toFixed(1)}%</td>`,
      market: `<td class="num b">${fmtUSD(p, { dash: "n/a" })}</td>`,
      trend: `<td class="num ${t && p >= 1 ? (t.pct >= 0 ? "up" : "down") : "dim"}">${t && p >= 1 ? fmtPct(t.pct) : "·"}</td>`,
      share: `<td><span class="share" style="width:${share ? Math.max(share * 0.9, 2) : 0}px"></span> ${share >= 1 ? share.toFixed(0) + "%" : ""}</td>`,
    };
    return `<tr data-i="${i}" class="${it === selected ? "sel" : ""}">${cols.map((c) => cell[c]).join("")}</tr>`;
  }).join("");
  return `<table class="ledger"><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

function rarityStack(session) {
  const total = session.total(), byR = {};
  session.items.forEach((it) => byR[it.card.rarity] = (byR[it.card.rarity] || 0) + (usd(it.card, it.variant) || 0));
  const rs = Object.entries(byR).sort((a, b) => b[1] - a[1]);
  return `<div class="stack">${rs.map(([r, v], i) => `<div title="${r}" style="width:${total ? (v / total) * 100 : 0}%;background:${RARITY_COLOR[i % RARITY_COLOR.length]}"></div>`).join("")}</div>
    <div class="legend">${rs.map(([r, v], i) => `<span><i style="background:${RARITY_COLOR[i % RARITY_COLOR.length]}"></i>${r} ${fmtUSD(v)}</span>`).join("")}</div>`;
}

// Trend is noise on penny cards, so only show it at $1+.
function trendFor(card, variant) {
  const p = usd(card, variant);
  return p != null && p >= 1 ? trend(card, variant) : null;
}

function confClass(c) { return c >= 0.95 ? "hi" : c >= 0.9 ? "mid" : "lo"; }
