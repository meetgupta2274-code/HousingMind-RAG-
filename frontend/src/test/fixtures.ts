import type { AppliedFilters, MetaResponse, SourceListing, StatsResult } from '../api/types'

export const meta: MetaResponse = {
  dataset: 'metro_india',
  dataset_version: 'testv1',
  data_year: 2020,
  listings: 28159,
  cities: [
    { name: 'Chennai', listings: 4195 },
    { name: 'Mumbai', listings: 6785 },
  ],
  amenities: [
    { key: 'gym', label: 'gym' },
    { key: 'swimming_pool', label: 'swimming pool' },
  ],
  source: 'Test source',
  license: 'CC0',
  example_questions: ['What is the median price of a 2 BHK in Chennai?'],
}

export const filters: AppliedFilters = {
  intent: 'both',
  cities: ['Mumbai'],
  localities: [{ city: 'Mumbai', locality: 'Powai', locality_key: 'powai' }],
  unmatched_localities: [],
  bedrooms: { min: 3, max: 3 },
  price_inr: { min: null, max: 40_000_000 },
  area_sqft: { min: null, max: null },
  resale: null,
  amenities: [],
  relaxed_amenities: ['swimming_pool'],
  group_by: 'none',
  sort_by: 'relevance',
  unsupported_places: [],
  parser: 'llm',
}

export const stats: StatsResult = {
  overall: {
    count: 34,
    price_mean: 18_120_559,
    price_median: 17_400_000,
    price_p25: 9_750_000,
    price_p75: 26_175_000,
    price_min: 2_600_000,
    price_max: 36_900_000,
    price_per_sqft_mean: 15_240,
    price_per_sqft_median: 11_915,
    area_median: 1397,
  },
  group_by: 'none',
  groups: [],
  groups_total: 0,
  amenity_coverage: {},
}

export const sources: SourceListing[] = [
  {
    ref: 1,
    listing_id: 'a1',
    city: 'Mumbai',
    locality: 'Powai',
    bedrooms: 3,
    area_sqft: 1502,
    price_inr: 2_600_000,
    price_per_sqft: 1731,
    resale: true,
    amenities: ['gym'],
    score: 0.8,
  },
]

/** A text/event-stream body, optionally split into awkward chunks. */
export function sseBody(text: string, chunkSize = 7): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(text)
  let offset = 0
  return new ReadableStream({
    pull(controller) {
      if (offset >= bytes.length) {
        controller.close()
        return
      }
      controller.enqueue(bytes.slice(offset, offset + chunkSize))
      offset += chunkSize
    },
  })
}

export function sseEvents(events: [string, unknown][]): string {
  return events.map(([event, data]) => `event: ${event}\r\ndata: ${JSON.stringify(data)}\r\n\r\n`).join('')
}

export const happyStream = sseEvents([
  ['filters', filters],
  ['stats', stats],
  ['sources', sources],
  ['token', { text: 'There are **34** homes. The cheapest is ' }],
  ['token', { text: 'in Powai [1].' }],
  [
    'done',
    {
      timings: { parse_ms: 1, stats_ms: 1, retrieval_ms: 1, answer_ms: 1, total_ms: 1544 },
      usage: { prompt_tokens: 1, completion_tokens: 1 },
      finish_reason: 'stop',
      request_id: 'req123456789abc',
    },
  ],
])

export function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  })
}

export function streamResponse(text: string, chunkSize = 7) {
  return new Response(sseBody(text, chunkSize), {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream', 'X-Request-ID': 'req123456789abc' },
  })
}
