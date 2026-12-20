import { describe, expect, it } from 'vitest'

import { citationRef, linkCitations } from './citations'
import { formatInr, formatInrShort, formatRange } from './format'

describe('formatInr', () => {
  it.each([
    [4_500_000, '₹45 lakh'],
    [6_711_000, '₹67.1 lakh'],
    [10_000_000, '₹1 crore'],
    [12_500_000, '₹1.25 crore'],
    [95_000, '₹95,000'],
    [null, '—'],
  ])('%s -> %s', (amount, text) => {
    expect(formatInr(amount)).toBe(text)
  })

  it('has a short form', () => {
    expect(formatInrShort(14_800_000)).toBe('₹1.48 Cr')
    expect(formatInrShort(8_450_000)).toBe('₹84.5 L')
  })
})

describe('formatRange', () => {
  const unit = (v: number) => `${v}`
  it.each([
    [{ min: 2, max: 3 }, '2–3'],
    [{ min: 3, max: 3 }, '3'],
    [{ min: 4, max: null }, '4+'],
    [{ min: null, max: 5 }, 'up to 5'],
    [{ min: null, max: null }, null],
  ])('%o -> %s', (range, text) => {
    expect(formatRange(range, unit)).toBe(text)
  })
})

describe('citations', () => {
  it('links only refs that exist, and leaves real links alone', () => {
    const text = 'See [1] and [2], not [9]. A [link](https://x.y) stays.'
    expect(linkCitations(text, new Set([1, 2]))).toBe(
      'See [1](#src-1) and [2](#src-2), not [9]. A [link](https://x.y) stays.',
    )
  })

  it('reads a ref back from the href', () => {
    expect(citationRef('#src-3')).toBe(3)
    expect(citationRef('https://example.com')).toBeNull()
    expect(citationRef(undefined)).toBeNull()
  })
})
