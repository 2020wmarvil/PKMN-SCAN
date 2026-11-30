// Variant guess until there's a foil detector (roadmap phase 5).
//
// 1. The TCGplayer price list says which variants exist; often only one does.
// 2. Modern English boosters come in a fixed order: commons, uncommons, then two
//    reverse holo slots, then the rare. Opened front to back, cards 8 and 9 are the
//    reverse holos, so those slots default to reverse holo when the card has one.
// 3. Elsewhere: normal if it exists (commons, uncommons, trainers), else holo (rares).
// The user fixes a wrong guess with one click on the card panel.
import type { CardInfo } from "./types";
import { variantsOf } from "./format";

export const REVERSE_SLOTS = new Set([7, 8]); // 0-based: the 8th and 9th card

export function guessVariant(card: CardInfo, slot: number): string | null {
  const vs = variantsOf(card);
  if (vs.length <= 1) return vs[0] ?? null;
  if (REVERSE_SLOTS.has(slot) && vs.includes("reverse-holofoil")) return "reverse-holofoil";
  for (const v of ["normal", "holofoil"]) if (vs.includes(v)) return v;
  return vs.find((v) => v !== "reverse-holofoil") ?? vs[0];
}
