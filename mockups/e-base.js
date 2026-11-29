// Shared behaviour for round 3 (E-direction) mockups. Needs common.js first.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
const UI = { selected: null, lastAdded: null, session: null };

// ---- Tooltip text ----
const TIPS = {
  total: "Sum of TCGplayer market prices for every card in this pack, using the detected variant of each.",
  count: "Cards scanned so far. A modern booster has 10.",
  best: "Most valuable card in this pack.",
  rest: "Pack value without the best pull. Shows how much the rest of the pack is worth.",
  conf: "Average match confidence across the pack.",
  match: "How sure the scanner is that this is the right card.\nUnder 90% is flagged red: double-check it.",
  trend: "Direction over the last 30 days, from Cardmarket (EU) average sale prices.\nHidden for cards under $1, where a few cents look like huge swings.",
  share: "This card's share of the total pack value.",
  variant: "Detected from the foil pattern as the card moves.\nClick a variant on the card panel to correct it.",
};

function priceTip(card, v) {
  const tp = card.pricing?.tcgplayer, p = tp?.[v];
  const lines = [];
  if (p) {
    lines.push(`TCGplayer · ${VARIANT_LABEL[v] || v}`);
    lines.push(`market  ${fmtUSD(p.marketPrice)}`);
    lines.push(`low ${fmtUSD(p.lowPrice)} · mid ${fmtUSD(p.midPrice)} · high ${fmtUSD(p.highPrice)}`);
  } else lines.push("No TCGplayer price listed for this card yet.");
  const cm = card.pricing?.cardmarket;
  if (cm?.trend != null) lines.push(`Cardmarket trend €${cm.trend.toFixed(2)}`);
  if (tp?.updated) lines.push(`Prices updated ${tp.updated.slice(0, 10)}`);
  return lines.join("\n");
}

function trendTip(card, v) {
  const t = trend(card, v), p = usd(card, v);
  if (!t) return "No Cardmarket history for this card.";
  const [a30, a7, a1] = t.pts;
  return `Cardmarket average sale price (EUR)\n30 days  €${a30.toFixed(2)}\n 7 days  €${a7.toFixed(2)}\n 1 day   €${a1.toFixed(2)}` +
    (p != null && p < 1 ? "\n\nHidden in the list: under $1 the % swings are noise." : "");
}

function variantBadge(v) {
  if (!v) return `<span class="badge none" data-tip="No variant priced yet">n/a</span>`;
  const cls = v === "reverse-holofoil" ? "rh" : v === "holofoil" ? "holo" : "";
  return `<span class="badge ${cls}" data-tip="${esc(TIPS.variant)}">${VARIANT_LABEL[v]}</span>`;
}

// ---- Tooltip + preview engine ----
function initTips() {
  const tip = document.createElement("div"); tip.className = "tip"; document.body.appendChild(tip);
  const pv = document.createElement("img"); pv.className = "preview"; document.body.appendChild(pv);
  let cur = null, mx = 0, my = 0;
  const place = () => {
    if (tip.style.display === "block") {
      const w = tip.offsetWidth, h = tip.offsetHeight;
      tip.style.left = Math.min(mx + 14, innerWidth - w - 8) + "px";
      tip.style.top = (my + 18 + h > innerHeight ? my - h - 10 : my + 18) + "px";
    }
    if (pv.style.display === "block") {
      const w = 250, h = 350;
      pv.style.left = (mx + 24 + w > innerWidth ? mx - w - 24 : mx + 24) + "px";
      pv.style.top = Math.max(8, Math.min(my - h / 2, innerHeight - h - 8)) + "px";
    }
  };
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest("[data-tip],[data-preview]");
    if (t === cur) return;
    cur = t;
    if (t?.dataset.preview) { pv.src = t.dataset.preview; pv.style.display = "block"; } else pv.style.display = "none";
    if (t?.dataset.tip && !t.dataset.preview) { tip.textContent = t.dataset.tip; tip.style.display = "block"; } else tip.style.display = "none";
    place();
  });
  document.addEventListener("mousemove", (e) => { mx = e.clientX; my = e.clientY; place(); });
}

// ---- Header ----
function headerHTML(label) {
  const k = (id, l, tip, cls = "") => `<div class="kpi" data-tip="${esc(tip)}"><div class="lbl">${l}</div><div class="v ${cls}" id="${id}">-</div></div>`;
  return `<div class="brand">PKMN//SCAN</div>
    ${k("k-total", "Pack value", TIPS.total, "amber")}${k("k-count", "Cards", TIPS.count)}${k("k-best", "Best pull", TIPS.best)}${k("k-rest", "W/o best", TIPS.rest)}${k("k-conf", "Avg match", TIPS.conf)}
    <div class="actions"><span class="lbl" style="margin-right:6px">${label}</span>
      <button id="reset" data-tip="Clear this pack and start over">new pack</button>
      <button id="finish" data-tip="End the pack and show the summary">finish</button>
      <button class="primary" id="scan" data-tip="Mockup only. The real app scans automatically when a card is held steady.">[space] scan</button></div>`;
}

function renderKPIs() {
  const st = packStats(UI.session);
  $("k-total").textContent = fmtUSD(st.total, { dash: "$0.00" });
  $("k-count").textContent = `${st.n}/10`;
  $("k-best").textContent = st.best ? fmtUSD(st.bestV, { dash: "-" }) : "-";
  $("k-rest").textContent = st.best ? fmtUSD(st.rest) : "-";
  $("k-conf").textContent = st.avgConf ? (st.avgConf * 100).toFixed(1) + "%" : "-";
  return st;
}

// ---- Card info panel ----
function sideHTML(it) {
  const c = it.card, v = it.variant, t = trendFor(c, v), vs = variantsOf(c);
  const facts = metaFacts(c).filter(([k]) => !["Set", "Number", "Rarity", "Released"].includes(k));
  return `
    <div class="lbl amber">${c.rarity}</div>
    <div class="n">${c.name}</div>
    <div class="lbl">${setInfo().name} · ${cardNumber(c)} · <span data-tip="${esc(TIPS.match)}">match <span style="color:${it.conf < 0.9 ? "var(--down)" : "var(--ink)"}">${(it.conf * 100).toFixed(1)}%</span></span></div>
    <div class="val" data-tip="${esc(priceTip(c, v))}">${fmtUSD(usd(c, v))}</div>
    <div class="lbl">TCGplayer market${v ? " · " + VARIANT_LABEL[v] : ""}</div>
    ${vs.length > 1 ? `<div class="vs">${vs.map((x) => `<span class="${x === v ? "on" : ""}" data-v="${x}" data-tip="${esc(x === v ? "Detected variant. " + priceTip(c, x) : "Switch to " + VARIANT_LABEL[x] + ". " + priceTip(c, x))}">${VARIANT_LABEL[x]} ${fmtUSD(usd(c, x), { dash: "?" })}${x === v ? '<span class="det">DETECTED</span>' : ""}</span>`).join("")}</div>` : ""}
    ${t ? `<div class="trend" data-tip="${esc(trendTip(c, v))}"><span class="${t.pct >= 0 ? "up" : "down"}">${sparkline(t.pts, { w: 130, h: 30 })}</span><span class="${t.pct >= 0 ? "up" : "down"}">${fmtPct(t.pct)}</span><span class="dim">30d</span></div>`
         : `<div class="trend dim" data-tip="${esc(trendTip(c, v))}">trend hidden under $1</div>`}
    <dl class="facts">${facts.map(([k, val]) => `<dt>${k}</dt><dd>${val}</dd>`).join("")}</dl>
    <details><summary>${c.category === "Trainer" ? "Effect" : "Attacks"}</summary>${attacksHTML(c)}${c.description ? `<p class="dim" style="font-style:italic">${c.description}</p>` : ""}</details>`;
}

function bindSide(el, it) {
  el.querySelectorAll(".vs span").forEach((s) => s.onclick = () => UI.session.setVariant(it, s.dataset.v));
}

// Renders card + side into `stage`, flipping the card only on a new selection.
function renderReveal(stage, animate, { cardClass = "" } = {}) {
  const it = UI.selected;
  stage.classList.toggle("hit", !!it && (usd(it.card, it.variant) || 0) >= 10);
  if (!it) { stage.innerHTML = '<div class="waiting"><b>Open a pack</b>Hold each card up to the camera, one at a time.</div>'; return; }
  if (animate || !stage.querySelector(".side")) stage.innerHTML = `<img class="card ${cardClass}" src="${cardImg(it.card)}" alt=""><div class="side"></div>`;
  const side = stage.querySelector(".side");
  side.innerHTML = sideHTML(it);
  bindSide(side, it);
}

function setCamStatus() {
  document.querySelectorAll(".cam").forEach((c) => c.classList.toggle("locked", !!UI.selected));
  const st = $("cam-st");
  if (st) st.textContent = UI.selected ? `● LOCKED  ${UI.selected.card.name.toUpperCase()}` : "● SCANNING  hold a card in the frame";
}

function camHTML() {
  return `<video id="video" muted playsinline></video><div class="cam-ph">webcam (allow camera access)</div><div class="cam-guide"><i></i><i></i><i></i><i></i></div><div class="cam-st" id="cam-st"></div>`;
}

// ---- Summary ----
function showSummary() {
  if (!UI.session.items.length) return;
  const st = packStats(UI.session);
  $("summary").innerHTML = `<div class="sbox">
    <div class="lbl">${setInfo().name} pack · ${st.n} cards</div>
    <div class="tv">${fmtUSD(st.total)}</div>
    <div class="sgrid">${UI.session.items.map((it) => `<div class="${it === st.best ? "best" : ""}" data-tip="${esc(it.card.name + "\n" + priceTip(it.card, it.variant))}"><img src="${cardImg(it.card, "low")}" alt=""><span>${fmtUSD(usd(it.card, it.variant), { dash: "n/a" })}</span></div>`).join("")}</div>
    <div class="srow">
      <div><span class="lbl">Best pull</span><b style="color:var(--gold)">${fmtUSD(st.bestV)}</b><span class="dim">${st.best.card.name}</span></div>
      <div><span class="lbl">Share from best</span><b>${(st.bestShare * 100).toFixed(0)}%</b></div>
      <div><span class="lbl">Everything else</span><b>${fmtUSD(st.rest)}</b></div>
      <div><span class="lbl">Avg match</span><b>${(st.avgConf * 100).toFixed(1)}%</b></div>
    </div>
    <div class="lbl">Value by rarity</div>${rarityStack(UI.session)}
    <p style="margin-top:22px"><button class="primary" id="again">[enter] open another pack</button></p></div>`;
  $("summary").classList.add("show");
  $("again").onclick = again;
}
function again() { $("summary").classList.remove("show"); UI.selected = null; UI.session.reset(); }

// ---- Boot ----
function bootE({ label, render }) {
  $("hdr").innerHTML = headerHTML(label);
  if (!$("summary")) { const s = document.createElement("div"); s.className = "summary"; s.id = "summary"; document.body.appendChild(s); }
  UI.session = createSession((s, added) => {
    if (added) { UI.selected = added; UI.lastAdded = added; }
    renderKPIs(); setCamStatus(); render(!!added);
    if (s.done() && added) setTimeout(showSummary, 1800);
  });
  UI.select = (it) => { UI.selected = it; UI.lastAdded = null; renderKPIs(); setCamStatus(); render(true); };
  $("scan").onclick = () => UI.session.next();
  $("finish").onclick = showSummary;
  $("reset").onclick = () => { UI.selected = null; UI.session.reset(); };
  document.addEventListener("keydown", (e) => { if (e.key === "Enter" && $("summary").classList.contains("show")) again(); });
  bindSpace(() => UI.session.next());
  initTips();
  if ($("video")) startWebcam($("video"));
  renderKPIs(); setCamStatus(); render(false);
}
