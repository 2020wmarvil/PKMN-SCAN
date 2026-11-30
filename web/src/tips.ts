// Tooltips (data-tip) and card image previews (data-preview) that follow the mouse.
// Returns a function that hides the preview (e.g. after the hovered row is removed).
export function initTips(): () => void {
  const tip = document.createElement("div");
  tip.className = "tip";
  document.body.appendChild(tip);
  const pv = document.createElement("img");
  pv.className = "preview";
  document.body.appendChild(pv);
  let cur: HTMLElement | null = null, mx = 0, my = 0;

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
    const t = (e.target as HTMLElement).closest<HTMLElement>("[data-tip],[data-preview]");
    if (t === cur) return;
    cur = t;
    if (t?.dataset.preview) { pv.src = t.dataset.preview; pv.style.display = "block"; } else pv.style.display = "none";
    if (t?.dataset.tip && !t.dataset.preview) { tip.textContent = t.dataset.tip; tip.style.display = "block"; } else tip.style.display = "none";
    place();
  });
  document.addEventListener("mousemove", (e) => { mx = e.clientX; my = e.clientY; place(); });
  // Elements under the mouse get re-rendered all the time; drop stale tips.
  setInterval(() => {
    if (cur && !cur.isConnected) { cur = null; tip.style.display = "none"; pv.style.display = "none"; }
  }, 300);
  return () => { cur = null; pv.style.display = "none"; tip.style.display = "none"; };
}
