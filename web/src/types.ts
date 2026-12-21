// Shapes returned by the Python server (server/scanner).

export interface Trend {
  points_eur: [number, number, number]; // Cardmarket 30d, 7d, 1d averages
  pct: number;
}

export interface VariantPrice {
  label: string;
  market: number | null;
  low: number | null;
  mid: number | null;
  high: number | null;
  trend: Trend | null;
  show_trend: boolean;
}

export interface PriceSummary {
  currency: "USD";
  updated: string | null;
  default_variant: string | null;
  variants: Record<string, VariantPrice>;
}

export interface Attack {
  name: string;
  cost?: string[];
  damage?: string | number;
  effect?: string;
}

export interface CardDetails {
  category?: string;
  illustrator?: string;
  hp?: number;
  types?: string[];
  stage?: string;
  evolveFrom?: string;
  trainerType?: string;
  energyType?: string;
  attacks?: Attack[];
  abilities?: { type?: string; name: string; effect?: string }[];
  effect?: string;
  weaknesses?: { type: string; value?: string }[];
  retreat?: number;
  regulationMark?: string;
  dexId?: number[];
  description?: string;
}

export interface CardInfo {
  id: string;
  name: string;
  number: string;
  set_id: string;
  set_name: string;
  set_total: number | null;
  set_code: string | null;
  series: string | null;
  release_date: string | null;
  rarity: string | null;
  image_url: string;
  price: PriceSummary;
  details: CardDetails;
  fetched_at: string;
}

export interface Match {
  card_id: string;
  confidence: number;
  art_confidence: number;
  art_similarity: number;
  printings: string[];
  printing_reason: string | null;
  card: CardInfo | null;
  ms: number;
}

export interface Pull {
  id: number;
  pack_id: number;
  slot: number;
  card_id: string;
  matched_card_id: string;
  corrected: number;
  variant: string | null;
  variant_set_by_user: number;
  confidence: number | null;
  scan_id: string | null;
  created_at: string;
}

export interface Pack {
  id: number;
  started_at: string;
  finished_at: string | null;
  total_usd: number | null;
  pulls: Pull[];
}

export interface SearchHit {
  id: string;
  name: string;
  local_id: string;
  rarity: string | null;
  set_id: string;
  set_name: string;
  official_count: number | null;
  image_url: string;
}

export interface FrameMsg {
  type: "frame";
  frame_size: [number, number];
  state: "searching" | "tracking" | "locked";
  seq: number;
  steady: number;
  detection: { corners: [number, number][] } | null;
  lock: { seq: number; scan_id: string | null; quick: boolean; match: Match | null } | null;
  proc_ms: number;
}

export interface SettingsMsg {
  type: "settings";
  identify: boolean;
  detector: string;
  sam_available: boolean;
}
