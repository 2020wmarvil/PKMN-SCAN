// Correction flow shared by mockups K, L and M (built on mockup I).
// Needs mock-data.js, mock-correct.js, common.js and e-base.js first.
//
// The fake scanner makes realistic mistakes so there is something to fix:
//   scan 8 (Eevee) comes back as a different Eevee print at 62%, with the right
//   one as the 2nd guess. Next-best guesses for every card are the real nearest
//   neighbours from the trained index (see mock-correct.js).
// "add reprint example" adds Turo's Scenario, whose art is identical in two sets.

const MC = window.MOCK_CORRECT;
const MISTAKES = { "me06-078": { shown: 0, conf: 0.62 } }; // index into that card's alts

// ---- Cards that aren't in the mock pack (alternatives, search results) ----
function briefCard(b) {
  if (!b) return null;
  const tp = {};
  for (const [k, v] of Object.entries(b.prices || {})) tp[k] = { marketPrice: v };
  return { id: b.id, name: b.name, localId: b.no, image: b.image, rarity: b.rarity || "", set: b.set, pricing: { tcgplayer: tp }, brief: true };
}
const cardsById = new Map(MC.cards.map(([id, name, no, set, image]) => [id, { id, name, no, set, image }]));
function anyCard(id) {
  return window.MOCK_PACK.find((c) => c.id === id)
    || briefCard(Object.values(MC.alts).flat().map((a) => a[0]).find((b) => b.id === id))
    || briefCard(Object.values(MC.printings).flat().find((b) => b.id === id))
    || briefCard(MC.reprint_demo.find((b) => b.id === id))
    || briefCard(cardsById.get(id));
}
const setOf = (c) => c.set || c.id.replace(/-[^-]+$/, "");
const setName = (c) => (MC.sets[setOf(c)] || [setOf(c)])[0];
function numberOf(c) {
  const total = (MC.sets[setOf(c)] || [])[1];
  return total ? `${c.localId}/${String(total).padStart(3, "0")}` : c.localId;
}
const lowImg = (c) => `${c.image}/low.webp`;

// ---- Session with mistakes and corrections ----
function withCorrections(session) {
  // Replaces the mock session's next(): the item has to carry its alternatives
  // before the first render.
  session.next = () => {
    if (session.cursor >= window.MOCK_PACK.length) return null;
    const truth = window.MOCK_PACK[session.cursor++];
    const conf = MOCK_CONF[truth.id] ?? 0.97 + Math.random() * 0.028;
    const item = { card: truth, truth, variant: defaultVariant(truth), conf, at: new Date() };
    const alts = (MC.alts[truth.id] || []).map(([b, sim]) => ({ card: briefCard(b), sim }));
    const m = MISTAKES[truth.id];
    if (m) {
      const wrong = alts[m.shown].card;
      item.card = wrong;
      item.variant = defaultVariant(wrong);
      item.conf = m.conf;
      item.alts = [{ card: truth, p: 0.31 }, ...alts.filter((a, i) => i !== m.shown).slice(0, 4).map((a, i) => ({ card: a.card, p: [0.04, 0.015, 0.01, 0.005][i] }))];
    } else {
      item.alts = alts.slice(0, 5).map((a, i) => ({ card: a.card, p: Math.max(0.0005, (1 - item.conf) * [0.6, 0.2, 0.1, 0.06, 0.04][i]) }));
    }
    // other printings with the same art as the card shown (none for the scripted mistake)
    item.printings = m ? [] : (MC.printings[truth.id] || []).map(briefCard).filter((c) => c.id !== truth.id);
    session.items.push(item);
    UI.selected = item; UI.lastAdded = item;
    UI.refresh(true);
    if (session.done()) setTimeout(showSummary, 1800);
    return item;
  };
  session.addReprint = () => {
    const [a, b] = MC.reprint_demo.map(briefCard);
    const item = { card: a, truth: a, variant: defaultVariant(a), conf: 0.5, at: new Date(), alts: [], printings: [b], reprint: true };
    session.items.push(item);
    return item;
  };
  return session;
}

const CORR = {
  choose(item, card, how) {
    if (card.id === item.card.id) return;
    item.prev = item.prev || { card: item.card, conf: item.conf, variant: item.variant };
    item.card = card;
    item.conf = 1;
    item.variant = defaultVariant(card);
    item.fixed = how || "picked";
    item.printings = (item.printings || []).filter((c) => c.id !== card.id).concat(item.prev.card.id !== card.id && item.reprint ? [item.prev.card] : []);
    toast(`Changed to <b>${esc(card.name)}</b> (${esc(setName(card))} ${esc(numberOf(card))}). The capture is saved with this label for accuracy tests.`, () => CORR.undo(item));
    UI.refresh();
  },
  confirm(item) {
    item.conf = 1; item.fixed = "confirmed";
    toast(`Confirmed <b>${esc(item.card.name)}</b>.`);
    UI.refresh();
  },
  undo(item) {
    if (!item.prev) return;
    Object.assign(item, item.prev); item.prev = null; item.fixed = null;
    UI.refresh();
  },
  rescan(item) {
    const i = UI.session.items.indexOf(item);
    UI.session.items.splice(i, 1);
    UI.selected = null;
    toast("Removed. Hold the card up again.");
    UI.refresh();
    // the real app waits for the next lock; the mock re-adds the right card
    setTimeout(() => {
      const again = { card: item.truth, truth: item.truth, variant: defaultVariant(item.truth), conf: 0.973, at: new Date(), alts: item.alts.filter((a) => a.card.id !== item.truth.id), printings: [] };
      UI.session.items.splice(i, 0, again);
      UI.selected = again; UI.lastAdded = again;
      UI.refresh(true);
    }, 900);
  },
  remove(item) {
    UI.session.items.splice(UI.session.items.indexOf(item), 1);
    if (UI.selected === item) UI.selected = null;
    toast(`Removed <b>${esc(item.card.name)}</b> from the pack.`, () => { UI.session.items.push(item); UI.refresh(); });
    UI.refresh();
  },
};

// ---- Search (name, or the number printed on the card) ----
function searchCards(q, scope) {
  q = q.trim().toLowerCase();
  if (!q) return [];
  const packSets = new Set(UI.session.items.map((it) => setOf(it.card)).concat(["me06"]));
  const num = q.match(/^#?(\d+)(?:\s*\/\s*(\d+))?$/);
  const norm = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
  const nq = norm(q);
  const hits = [];
  for (const [id, name, no, set, image] of MC.cards) {
    if (scope === "pack" && !packSets.has(set)) continue;
    let score = -1;
    if (num) {
      if (parseInt(no, 10) === +num[1] && (!num[2] || +(MC.sets[set] || [])[1] === +num[2])) score = 3;
    } else {
      const n = norm(name);
      if (n.startsWith(nq)) score = 2; else if (n.includes(nq)) score = 1;
    }
    if (score >= 0) hits.push({ id, score, date: (MC.sets[set] || [])[2] || "" });
  }
  hits.sort((a, b) => b.score - a.score || b.date.localeCompare(a.date));
  return hits.slice(0, 30).map((h) => anyCard(h.id));
}

// ---- Shared bits of markup ----
// What the webcam captured: the true card, made to look like a C920 capture.
function captureHTML(item, cls = "") {
  return `<div class="capshot ${cls}" data-tip="What the camera captured (flattened)"><img src="${cardImg(item.truth)}" alt=""></div>`;
}
function candTile(card, { p, key, sel, note } = {}) {
  const price = usd(card, defaultVariant(card));
  return `<button class="cand ${sel ? "sel" : ""}" data-id="${card.id}" data-preview="${cardImg(card)}">
    ${key ? `<span class="key">${key}</span>` : ""}
    <img src="${lowImg(card)}" alt="" loading="lazy">
    <span class="cn">${esc(card.name)}</span>
    <span class="cs">${esc(setName(card))} · ${esc(numberOf(card))}</span>
    <span class="cp">${p != null ? `<b>${p < 0.01 ? "<1" : (p * 100).toFixed(0)}%</b> · ` : ""}${fmtUSD(price, { dash: "no price" })}${note ? ` · ${note}` : ""}</span>
  </button>`;
}
function confLine(it) {
  if (it.fixed === "picked") return `<span class="fixtag" data-tip="You corrected this card.">corrected by you</span>`;
  if (it.fixed === "confirmed") return `<span class="fixtag ok" data-tip="You confirmed this card.">confirmed</span>`;
  const low = it.conf < 0.9;
  return `<span data-tip="${esc(TIPS.match)}">match <span style="color:${low ? "var(--down)" : "var(--ink)"}">${(it.conf * 100).toFixed(1)}%</span></span>`;
}

// Side panel that also works for cards outside the mock set.
function sideFixHTML(it, extra) {
  const c = it.card;
  if (!c.brief) {
    const html = sideHTML(it).replace(/<span data-tip="[^"]*">match <span[^>]*>[\d.]+%<\/span><\/span>/, confLine(it));
    return html.replace(/(<div class="val")/, `${extra || ""}$1`);
  }
  const v = it.variant, vs = variantsOf(c);
  return `<div class="lbl amber">${esc(c.rarity || "")}</div>
    <div class="n">${esc(c.name)}</div>
    <div class="lbl">${esc(setName(c))} · ${esc(numberOf(c))} · ${confLine(it)}</div>
    ${extra || ""}
    <div class="val">${fmtUSD(usd(c, v))}</div>
    <div class="lbl">TCGplayer market${v ? " · " + VARIANT_LABEL[v] : ""}</div>
    ${vs.length > 1 ? `<div class="vs">${vs.map((x) => `<span class="${x === v ? "on" : ""}" data-v="${x}">${VARIANT_LABEL[x]} ${fmtUSD(usd(c, x), { dash: "?" })}</span>`).join("")}</div>` : ""}
    <p class="dim" style="font-size:12.5px">Full card details load from the server once picked (mockup shows the basics).</p>`;
}

function renderRevealFix(stage, animate, extraFor) {
  const it = UI.selected;
  stage.classList.toggle("hit", !!it && (usd(it.card, it.variant) || 0) >= 10);
  if (!it) { stage.innerHTML = '<div class="waiting"><b>Open a pack</b>Hold each card up to the camera, one at a time.</div>'; return; }
  const key = it.card.id;
  if (animate || stage.dataset.card !== key || !stage.querySelector(".side")) {
    stage.innerHTML = `<img class="card" src="${cardImg(it.card)}" alt=""><div class="side"></div>`;
    stage.dataset.card = key;
  }
  const side = stage.querySelector(".side");
  side.innerHTML = sideFixHTML(it, extraFor ? extraFor(it) : "");
  side.querySelectorAll(".vs span").forEach((s) => s.onclick = () => UI.session.setVariant(it, s.dataset.v));
  return side;
}

// Slots with a "corrected" or "check me" marker.
function renderSlotsFix(el, animate, onSlot) {
  const items = UI.session.items;
  let html = "";
  for (let i = 0; i < Math.max(10, items.length); i++) {
    const it = items[i];
    if (!it) { html += `<div class="slot" data-tip="Slot ${i + 1}: waiting for a card"><div class="art">${i + 1}</div></div>`; continue; }
    const c = it.card, v = it.variant, p = usd(c, v);
    const mark = it.fixed ? `<span class="fixm" data-tip="${it.fixed === "picked" ? "Corrected by you" : "Confirmed by you"}">✓</span>`
      : it.conf < 0.9 ? `<span class="lowc" data-tip="Low match: check this card">${(it.conf * 100).toFixed(0)}%</span>` : "";
    html += `<div class="slot filled ${it === UI.selected ? "sel" : ""} ${p >= 10 ? "hit" : ""} ${!it.fixed && it.conf < 0.9 ? "warn" : ""} ${animate && it === UI.lastAdded ? "new" : ""}" data-i="${i}">
      <div class="art" data-preview="${cardImg(c)}"><img src="${lowImg(c)}" alt=""><span class="no">${i + 1}</span>${mark}</div>
      <div class="p ${p == null ? "na" : ""}">${fmtUSD(p, { dash: "no price" })}</div>
      <div class="meta">${v && v !== "normal" ? variantBadge(v) : ""}</div>
    </div>`;
  }
  el.innerHTML = html;
  el.querySelectorAll(".slot[data-i]").forEach((s) => s.onclick = (e) => onSlot(items[+s.dataset.i], s, e));
}

// ---- Toast with undo ----
function toast(html, undo) {
  let t = $("toast");
  if (!t) { t = document.createElement("div"); t.id = "toast"; t.className = "toast"; document.body.appendChild(t); }
  t.innerHTML = `<span>${html}</span>${undo ? '<button id="toast-undo">undo [ctrl+z]</button>' : ""}`;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 5000);
  UI.lastUndo = undo || null;
  if (undo) $("toast-undo").onclick = () => { undo(); t.classList.remove("show"); UI.lastUndo = null; };
}
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "z" && UI.lastUndo) { e.preventDefault(); UI.lastUndo(); UI.lastUndo = null; $("toast")?.classList.remove("show"); }
});

// Boot a correction mockup: mockup I plus the correction pieces.
function bootFix({ label, render }) {
  bootE({ label, render: (animate) => render(animate) });
  withCorrections(UI.session);
  UI.refresh = (animate) => { renderKPIs(); setCamStatus(); render(!!animate); };
  const acts = document.querySelector(".actions");
  const b = document.createElement("button");
  b.textContent = "add reprint example";
  b.dataset.tip = "Adds Turo's Scenario: the same art was printed in Paradox Rift and Prismatic Evolutions, so the scanner can't tell which from the picture alone.";
  b.onclick = () => { const it = UI.session.addReprint(); UI.selected = it; UI.lastAdded = it; UI.refresh(true); };
  acts.insertBefore(b, acts.firstChild.nextSibling);
}
