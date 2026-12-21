// PKMN//SCAN UI: mockup I (pack slots) with mockup N (replace by search), live.
import "./styles.css";
import { api } from "./api";
import {
  $, TIPS, attacksHTML, cardNumber, esc, fmtPct, fmtUSD, metaFacts, priceTip, sparkline,
  trendFor, trendTip, variantBadge, variantLabel, variantsOf,
} from "./format";
import { type Item, PackState } from "./pack";
import { Scanner, drawOutline } from "./scanner";
import { initTips } from "./tips";
import type { FrameMsg, SearchHit, SettingsMsg } from "./types";

const HIT_USD = 10; // gold glow at or above this
const PACK_SIZE = 10;

const UI = {
  selected: null as Item | null,
  lastAdded: null as Item | null,
  finding: false,
  query: "",
  kb: 0,
  results: [] as SearchHit[],
  connected: false,
  camera: null as boolean | null,
  settings: null as SettingsMsg | null,
  last: null as FrameMsg | null,
};

const pack = new PackState((added) => {
  if (added) { UI.selected = added; UI.lastAdded = added; }
  else if (UI.selected && !pack.items.includes(UI.selected)) UI.selected = pack.items.at(-1) ?? null;
  render(!!added);
});

const conf = (it: Item) => (it.pull.corrected ? 1 : it.pull.confidence ?? 1);

// ------------------------------------------------------------------ header

function headerHTML() {
  const k = (id: string, l: string, tip: string, cls = "") =>
    `<div class="kpi" data-tip="${esc(tip)}"><div class="lbl">${l}</div><div class="v ${cls}" id="${id}">-</div></div>`;
  return `<div class="brand">PKMN//SCAN</div>
    ${k("k-total", "Pack value", TIPS.total, "amber")}${k("k-count", "Cards", TIPS.count)}${k("k-best", "Best pull", TIPS.best)}${k("k-rest", "W/o best", TIPS.rest)}${k("k-conf", "Avg match", TIPS.conf)}
    <div class="actions">
      <span class="lbl" id="conn-l" data-tip="Connection to the local scan server"><span class="conn" id="conn"></span><span id="conn-t">connecting</span></span>
      <button id="mirror" data-tip="Flip the camera preview like a mirror. Scanning is not affected.">mirror</button>
      <a href="/debug" target="_blank"><button data-tip="Open the scanner's debug page (detection, timings, settings)">debug</button></a>
      <button id="reset" data-tip="Save this pack to history and start a new one">new pack</button>
      <button class="primary" id="finish" data-tip="End the pack and show the summary">finish</button>
    </div>`;
}

function renderKPIs() {
  const st = pack.stats();
  $("k-total").textContent = fmtUSD(st.total, { dash: "$0.00" });
  $("k-count").textContent = `${st.n}/${PACK_SIZE}`;
  $("k-best").textContent = st.best ? fmtUSD(st.bestV, { dash: "-" }) : "-";
  $("k-rest").textContent = st.best ? fmtUSD(st.rest) : "-";
  const confs = pack.items.map(conf);
  $("k-conf").textContent = confs.length ? ((confs.reduce((a, b) => a + b, 0) / confs.length) * 100).toFixed(1) + "%" : "-";
}

// ------------------------------------------------------------------ reveal

function sideHTML(it: Item) {
  const c = it.card, v = it.pull.variant, t = trendFor(c, v), vs = variantsOf(c);
  const userSet = !!it.pull.variant_set_by_user;
  const cf = conf(it);
  const facts = metaFacts(c);
  const m = it.match;
  const printingNote = m && m.printings.length > 1 && !it.pull.corrected
    ? `<div class="note ${m.printing_reason?.startsWith("guess") ? "warn" : ""}" data-tip="${esc("Same art printed in: " + m.printings.join(", "))}">Same art in ${m.printings.length} sets. Set from: ${esc(m.printing_reason || "best match")}</div>`
    : "";
  const matchLine = it.pull.corrected
    ? `<span data-tip="You replaced the scanner's match (${esc(it.pull.matched_card_id)}). Saved as a labelled capture.">corrected by you</span>`
    : `<span data-tip="${esc(TIPS.match)}">match <span style="color:${cf < 0.9 ? "var(--down)" : "var(--ink)"}">${(cf * 100).toFixed(1)}%</span></span>`;
  return `
    <div class="lbl amber">${esc(c.rarity || "")}</div>
    <div class="n">${esc(c.name)}</div>
    <div class="lbl">${esc(c.set_name)}${c.set_code ? ` (${esc(c.set_code)})` : ""} · ${esc(cardNumber(c))} · ${matchLine}</div>
    ${printingNote}
    <div class="val" data-tip="${esc(priceTip(c, v))}">${fmtUSD(it.pull.variant ? c.price.variants[it.pull.variant]?.market : null)}</div>
    <div class="lbl">TCGplayer market${v ? " · " + esc(variantLabel(v)) : ""}</div>
    ${vs.length > 1 ? `<div class="vs">${vs.map((x) => {
      const on = x === v, p = c.price.variants[x]?.market ?? null;
      const tag = on ? `<span class="det ${userSet ? "" : "guess"}">${userSet ? "SET" : "GUESS"}</span>` : "";
      const tip = on ? (userSet ? "Variant set by you. " : TIPS.variant + "\n\n") + priceTip(c, x) : `Switch to ${variantLabel(x)}.\n` + priceTip(c, x);
      return `<span class="${on ? "on" : ""}" data-v="${esc(x)}" data-tip="${esc(tip)}">${esc(variantLabel(x))} ${fmtUSD(p, { dash: "?" })}${tag}</span>`;
    }).join("")}</div>` : ""}
    ${t ? `<div class="trend" data-tip="${esc(trendTip(c, v))}"><span class="${t.pct >= 0 ? "up" : "down"}">${sparkline(t.points_eur, { w: 130, h: 30 })}</span><span class="${t.pct >= 0 ? "up" : "down"}">${fmtPct(t.pct)}</span><span class="dim">30d</span></div>`
        : `<div class="trend dim" data-tip="${esc(trendTip(c, v))}">trend hidden under $1</div>`}
    ${facts.length ? `<dl class="facts">${facts.map(([k, val]) => `<dt>${k}</dt><dd>${val}</dd>`).join("")}</dl>` : ""}
    ${attacksHTML(c) ? `<details><summary>${c.details.category === "Trainer" ? "Effect" : "Attacks"}</summary>${attacksHTML(c)}${c.details.description ? `<p class="dim" style="font-style:italic">${esc(c.details.description)}</p>` : ""}</details>` : ""}`;
}

function renderReveal(animate: boolean) {
  const el = $("reveal"), it = UI.selected;
  const hit = !!it && (pack.price(it) || 0) >= HIT_USD;
  el.classList.toggle("hit", hit);
  $("stage").classList.toggle("hit", hit);
  if (!it) {
    UI.finding = false;
    el.innerHTML = '<div class="waiting"><b>Open a pack</b>Hold each card up to the camera, one at a time.</div>';
    return;
  }
  const img = el.querySelector<HTMLImageElement>("img.card");
  if (animate || !img || img.dataset.id !== it.card.id) {
    UI.finding = false;
    el.innerHTML = `<div class="cardwrap"><img class="card" src="${it.card.image_url}" data-id="${esc(it.card.id)}" alt="">
      <div class="acts"><button id="rep" data-tip="Wrong card? Replace it with any card.">replace</button><button class="rm" id="rm" data-tip="Not a card from this pack (or scanned twice): remove it">remove</button></div></div><div class="side"></div>`;
    $("rep").onclick = openFinder;
    $("rm").onclick = () => { const x = UI.selected; if (x) void pack.remove(x).then(syncPackSets); };
  }
  const side = el.querySelector<HTMLElement>(".side")!;
  const scroll = side.scrollTop;
  side.innerHTML = sideHTML(it);
  side.scrollTop = scroll;
  side.querySelectorAll<HTMLElement>(".vs span[data-v]").forEach((s) => (s.onclick = () => {
    if (s.dataset.v !== it.pull.variant) void pack.setVariant(it, s.dataset.v!);
  }));
  if (UI.finding) drawFinder();
}

// ------------------------------------------------------------------ replace (mockup N)

let searchTimer = 0, searchSeq = 0;

function openFinder() { UI.finding = true; UI.query = ""; UI.kb = 0; UI.results = []; drawFinder(); }
function closeFinder() { UI.finding = false; document.querySelector(".finder")?.remove(); }

function drawFinder() {
  const wrap = document.querySelector(".cardwrap");
  if (!wrap) return;
  if (!wrap.querySelector(".finder")) {
    wrap.insertAdjacentHTML("beforeend", `<div class="finder">
      <div class="hd"><span class="lbl">Replace with</span><button class="linkbtn" id="fclose">close <span class="kbd">Esc</span></button></div>
      <input class="search" id="fq" placeholder="card name or number (e.g. eevee, 078, 078/103)" autocomplete="off" spellcheck="false">
      <div class="list" id="flist"></div></div>`);
    $("fclose").onclick = closeFinder;
    const q = $<HTMLInputElement>("fq");
    q.value = UI.query;
    q.oninput = () => {
      UI.query = q.value; UI.kb = 0;
      clearTimeout(searchTimer);
      searchTimer = window.setTimeout(runSearch, 120);
    };
    q.focus();
  }
  drawList();
}

async function runSearch() {
  const q = UI.query.trim(), my = ++searchSeq;
  if (!q) { UI.results = []; drawList(); return; }
  try {
    const res = await api.search(q);
    if (my === searchSeq) { UI.results = res; drawList(); }
  } catch (e) { console.warn(e); }
}

function drawList() {
  const list = document.getElementById("flist");
  if (!list) return;
  const q = UI.query.trim();
  list.innerHTML = !q ? '<div class="empty">Type to search every card.</div>'
    : UI.results.map((c, i) => `<button class="r ${i === UI.kb ? "kb" : ""}" data-id="${esc(c.id)}" data-preview="${esc(c.image_url)}"><img src="${esc(c.image_url)}" alt="" loading="lazy"><span><b>${esc(c.name)}</b><br><span class="s">${esc(c.set_name)}</span></span><span class="s">${esc(c.local_id)}${c.official_count ? "/" + String(c.official_count).padStart(3, "0") : ""}</span></button>`).join("")
      || '<div class="empty">No cards found.</div>';
  list.querySelectorAll<HTMLElement>(".r").forEach((b) => (b.onclick = () => replaceWith(b.dataset.id!)));
  list.querySelector(".kb")?.scrollIntoView({ block: "nearest" });
}

function replaceWith(id: string) {
  const it = UI.selected;
  closeFinder();
  hidePreview();
  if (!it || id === it.card.id) return;
  void pack.replace(it, id).then(() => { syncPackSets(); render(true); });
}

// ------------------------------------------------------------------ slots + totals

const RARITY_COLOR = ["#ffb000", "#7bd88f", "#5bb4ff", "#d58bff", "#ff6b5b", "#9aa090"];

function rarityStack() {
  const total = pack.total(), byR: Record<string, number> = {};
  pack.items.forEach((it) => (byR[it.card.rarity || "?"] = (byR[it.card.rarity || "?"] || 0) + (pack.price(it) || 0)));
  const rs = Object.entries(byR).sort((a, b) => b[1] - a[1]);
  return `<div class="stack">${rs.map(([r, v], i) => `<div title="${esc(r)}" style="width:${total ? (v / total) * 100 : 0}%;background:${RARITY_COLOR[i % RARITY_COLOR.length]}"></div>`).join("")}</div>
    <div class="legend">${rs.map(([r, v], i) => `<span><i style="background:${RARITY_COLOR[i % RARITY_COLOR.length]}"></i>${esc(r)} ${fmtUSD(v)}</span>`).join("")}</div>`;
}

function renderSlots(animate: boolean) {
  const items = pack.items;
  let html = "";
  for (let i = 0; i < Math.max(PACK_SIZE, items.length); i++) {
    const it = items[i];
    if (!it) { html += `<div class="slot" data-tip="Slot ${i + 1}: waiting for a card"><div class="art">${i + 1}</div></div>`; continue; }
    const c = it.card, v = it.pull.variant, p = pack.price(it), t = trendFor(c, v), cf = conf(it);
    html += `<div class="slot filled ${it === UI.selected ? "sel" : ""} ${(p || 0) >= HIT_USD ? "hit" : ""} ${animate && it === UI.lastAdded ? "new" : ""}" data-i="${i}" data-preview="${esc(c.image_url)}">
      <div class="art"><img src="${esc(c.image_url)}" alt=""><span class="no">${i + 1}</span>${cf < 0.9 ? `<span class="lowc">${(cf * 100).toFixed(0)}%</span>` : ""}</div>
      <div class="p ${p == null ? "na" : ""}">${fmtUSD(p, { dash: "no price" })}</div>
      <div class="meta">${v && v !== "normal" ? variantBadge(v) : ""}${t ? `<span class="${t.pct >= 0 ? "up" : "down"}">${t.pct >= 0 ? "▲" : "▼"}${Math.abs(t.pct).toFixed(0)}%</span>` : ""}</div>
    </div>`;
  }
  $("slots").innerHTML = html;
  $("slots").querySelectorAll<HTMLElement>(".slot[data-i]").forEach((el) => (el.onclick = () => select(items[+el.dataset.i!])));
  const st = pack.stats();
  $("totals").innerHTML = `
    <div data-tip="${esc(TIPS.total)}"><div class="lbl">Pack value</div><div class="big">${fmtUSD(st.total, { dash: "$0.00" })}</div></div>
    <div data-tip="${esc(TIPS.rest)}"><div class="lbl">Without best pull</div><div class="mono" style="font-size:17px;font-weight:700">${st.best ? fmtUSD(st.rest) : "-"}</div></div>
    <div><div class="lbl" data-tip="How the pack's value splits across rarities.">Value by rarity</div>${st.n ? rarityStack() : '<div class="legend">-</div>'}</div>`;
}

function select(it: Item) { UI.selected = it; UI.lastAdded = null; render(true); }

// ------------------------------------------------------------------ camera status

function camStatus() {
  const st = $("cam-st"), m = UI.last;
  $("cam").classList.toggle("locked", m?.state === "locked");
  let text: string;
  if (UI.camera === false) text = "● NO CAMERA  allow webcam access and reload";
  else if (!UI.connected) text = "● OFFLINE  start the scan server (see README)";
  else if (UI.settings && !UI.settings.identify) text = "● NO IDENTIFIER  build the model and index (see README)";
  else if (!m || m.state === "searching") text = "● SCANNING  hold a card up to the camera";
  else if (m.state === "tracking") text = "● FOUND  hold it still";
  else text = `● LOCKED  ${(UI.selected?.card.name || "").toUpperCase()}`;
  st.textContent = text;
}

let toastTimer = 0;
function toast(msg: string, ms = 2500) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => t.classList.remove("show"), ms);
}

// ------------------------------------------------------------------ summary

const summaryOpen = () => $("summary").classList.contains("show");

function showSummary() {
  if (!pack.items.length || summaryOpen()) return;
  closeFinder();
  const st = pack.stats();
  const confs = pack.items.map(conf), avg = confs.reduce((a, b) => a + b, 0) / confs.length;
  const sets = [...new Set(pack.items.map((i) => i.card.set_name))].join(" / ");
  $("summary").innerHTML = `<div class="sbox">
    <div class="lbl">${esc(sets)} pack · ${st.n} cards</div>
    <div class="tv">${fmtUSD(st.total)}</div>
    <div class="sgrid">${pack.items.map((it) => `<div class="${it === st.best ? "best" : ""}" data-tip="${esc(it.card.name + "\n" + priceTip(it.card, it.pull.variant))}"><img src="${esc(it.card.image_url)}" alt=""><span>${fmtUSD(pack.price(it), { dash: "n/a" })}</span></div>`).join("")}</div>
    <div class="srow">
      <div><span class="lbl">Best pull</span><b style="color:var(--gold)">${fmtUSD(st.bestV)}</b><span class="dim">${esc(st.best?.card.name)}</span></div>
      <div><span class="lbl">Share from best</span><b>${(st.bestShare * 100).toFixed(0)}%</b></div>
      <div><span class="lbl">Everything else</span><b>${fmtUSD(st.rest)}</b></div>
      <div><span class="lbl">Avg match</span><b>${(avg * 100).toFixed(1)}%</b></div>
    </div>
    <div class="lbl">Value by rarity</div>${rarityStack()}
    <p style="margin-top:22px"><button class="primary" id="again">[enter] open another pack</button> <button id="back">[esc] back to this pack</button></p></div>`;
  $("summary").classList.add("show");
  $("again").onclick = again;
  $("back").onclick = () => $("summary").classList.remove("show");
  void pack.finish();
}

async function again() {
  $("summary").classList.remove("show");
  UI.selected = null;
  await pack.newPack();
  scanner.send({ new_pack: true });
}

// ------------------------------------------------------------------ scanning

let adding = Promise.resolve();

function onLock(lock: NonNullable<FrameMsg["lock"]>) {
  const match = lock.match;
  // a lock that doesn't become a pull: drop its saved frames on the server
  const skip = (msg: string) => { toast(msg); if (lock.scan_id) scanner.send({ discard_scan: lock.scan_id }); };
  if (!match) { skip("Card captured, but the identifier isn't available"); return; }
  if (summaryOpen()) { skip("Pack finished: press Enter for the next pack"); return; }
  adding = adding.then(async () => {
    const lastItem = pack.items.at(-1);
    // the card still in view (or shown again) after it was added, or after the user replaced it
    if (lastItem && (lastItem.card.id === match.card_id || lastItem.pull.matched_card_id === match.card_id)) {
      skip(`Same card as slot ${pack.items.length}, skipped`);
      return;
    }
    try {
      const it = await pack.addFromMatch(match, lock.scan_id);
      syncPackSets();
      void pack.refreshPrices(it);
      if (pack.items.length === PACK_SIZE) setTimeout(showSummary, 1800);
    } catch (e) {
      console.error(e);
      skip("Couldn't save the card (server error)");
    }
  });
}

function syncPackSets() { scanner.send({ pack_sets: pack.packSets() }); }

const video = $<HTMLVideoElement>("video");
const overlay = $<HTMLCanvasElement>("overlay");
const scanner = new Scanner(video, {
  frame(m) {
    UI.last = m;
    drawOutline(overlay, video, m);
    if (m.lock) onLock(m.lock);
    camStatus();
  },
  settings(m) { UI.settings = m; camStatus(); },
  connection(ok) {
    UI.connected = ok;
    $("conn").classList.toggle("ok", ok);
    $("conn-t").textContent = ok ? "live" : "offline";
    if (ok) syncPackSets();
    camStatus();
  },
  camera(ok, err) {
    UI.camera = ok;
    video.classList.toggle("live", ok);
    $("cam-ph").textContent = ok ? "" : "webcam unavailable: " + (err || "");
    camStatus();
  },
});

// ------------------------------------------------------------------ render + boot

let hidePreview = () => {};

function render(animate: boolean) {
  renderKPIs();
  renderReveal(animate);
  renderSlots(animate);
  camStatus();
}

function boot() {
  $("hdr").innerHTML = headerHTML();
  const mirrored = localStorage.getItem("mirror") !== "0";
  $("cam").classList.toggle("mirror", mirrored);
  $("mirror").classList.toggle("primary", mirrored);
  $("mirror").onclick = () => {
    const on = !$("cam").classList.contains("mirror");
    $("cam").classList.toggle("mirror", on);
    $("mirror").classList.toggle("primary", on);
    localStorage.setItem("mirror", on ? "1" : "0");
  };
  $("finish").onclick = showSummary;
  $("reset").onclick = () => { UI.selected = null; void pack.newPack().then(() => scanner.send({ new_pack: true })); };

  document.addEventListener("keydown", (e) => {
    if (summaryOpen()) {
      if (e.key === "Enter") { e.preventDefault(); void again(); }
      else if (e.key === "Escape") $("summary").classList.remove("show");
      return;
    }
    if (!UI.finding) return;
    const n = UI.results.length;
    if (e.key === "Escape") closeFinder();
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      UI.kb = Math.max(0, Math.min(n - 1, UI.kb + (e.key === "ArrowDown" ? 1 : -1)));
      drawList();
    } else if (e.key === "Enter" && n) { e.preventDefault(); replaceWith(UI.results[UI.kb].id); }
  });
  addEventListener("resize", () => drawOutline(overlay, video, UI.last));

  hidePreview = initTips();
  render(false);
  pack.load().then(() => {
    UI.selected = pack.items.at(-1) ?? null;
    render(false);
    syncPackSets();
  }).catch((e) => { console.error(e); toast("Couldn't load the pack from the server", 6000); });
  void scanner.start();
}

boot();
