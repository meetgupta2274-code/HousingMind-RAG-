// Mirrors backend/app/schemas/query.py. Keep the two in step.

export type Intent = 'statistics' | 'listings' | 'both' | 'out_of_scope'
export type GroupBy = 'none' | 'city' | 'locality' | 'bedrooms'
export type SortBy =
  | 'relevance'
  | 'price_low'
  | 'price_high'
  | 'price_per_sqft_low'
  | 'price_per_sqft_high'
  | 'area_large'

export interface NumRange {
  min: number | null
  max: number | null
}

export interface ResolvedLocality {
  city: string
  locality: string
  locality_key: string
}

export interface AppliedFilters {
  intent: Intent
  cities: string[]
  localities: ResolvedLocality[]
  unmatched_localities: string[]
  bedrooms: NumRange
  price_inr: NumRange
  area_sqft: NumRange
  resale: boolean | null
  amenities: string[]
  relaxed_amenities: string[]
  group_by: GroupBy
  sort_by: SortBy
  unsupported_places: string[]
  parser: 'llm' | 'rules'
}

export interface Summary {
  count: number
  price_mean: number | null
  price_median: number | null
  price_p25: number | null
  price_p75: number | null
  price_min: number | null
  price_max: number | null
  price_per_sqft_mean: number | null
  price_per_sqft_median: number | null
  area_median: number | null
}

export interface GroupSummary extends Summary {
  group: string
}

export interface StatsResult {
  overall: Summary
  group_by: GroupBy
  groups: GroupSummary[]
  groups_total: number
  amenity_coverage: Record<string, number>
}

export interface SourceListing {
  ref: number
  listing_id: string
  city: string
  locality: string
  bedrooms: number
  area_sqft: number
  price_inr: number
  price_per_sqft: number
  resale: boolean
  amenities: string[]
  score: number | null
}

export interface Timings {
  parse_ms: number
  stats_ms: number
  retrieval_ms: number
  answer_ms: number
  total_ms: number
}

export interface DoneEvent {
  timings: Timings
  usage: { prompt_tokens: number; completion_tokens: number }
  finish_reason: string | null
  cached?: boolean
  request_id: string
}

export interface ApiErrorBody {
  code: string
  message: string
  request_id?: string
}

export interface MetaResponse {
  dataset: string
  dataset_version: string
  data_year: number
  listings: number
  cities: { name: string; listings: number }[]
  amenities: { key: string; label: string }[]
  source: string
  license: string
  example_questions: string[]
}
