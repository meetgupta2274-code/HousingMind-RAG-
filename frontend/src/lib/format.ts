// Indian number formatting: lakh and crore.

const LAKH = 100_000
const CRORE = 10_000_000

function trim(value: number, digits: number): string {
  return value.toFixed(digits).replace(/\.?0+$/, '')
}

/** 8_500_000 -> "₹85 lakh", 12_500_000 -> "₹1.25 crore", 95_000 -> "₹95,000" */
export function formatInr(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || Number.isNaN(amount)) return '—'
  if (amount >= CRORE) return `₹${trim(amount / CRORE, 2)} crore`
  if (amount >= LAKH) return `₹${trim(amount / LAKH, 1)} lakh`
  return `₹${amount.toLocaleString('en-IN')}`
}

/** Short form for tight places: "₹1.25 Cr", "₹85 L" */
export function formatInrShort(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || Number.isNaN(amount)) return '—'
  if (amount >= CRORE) return `₹${trim(amount / CRORE, 2)} Cr`
  if (amount >= LAKH) return `₹${trim(amount / LAKH, 1)} L`
  return `₹${amount.toLocaleString('en-IN')}`
}

export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return value.toLocaleString('en-IN')
}

export function formatRange(
  range: { min: number | null; max: number | null },
  unit: (v: number) => string,
): string | null {
  const { min, max } = range
  if (min !== null && max !== null) return min === max ? unit(min) : `${unit(min)}–${unit(max)}`
  if (min !== null) return `${unit(min)}+`
  if (max !== null) return `up to ${unit(max)}`
  return null
}

export function formatSeconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`
}
