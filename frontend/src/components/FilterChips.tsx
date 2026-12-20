import type { AppliedFilters } from '../api/types'
import { formatInrShort, formatNumber, formatRange } from '../lib/format'

interface Props {
  filters: AppliedFilters
  amenityLabel: (key: string) => string
}

/** "What I searched for": makes the system's reading of the question visible and checkable. */
export function FilterChips({ filters, amenityLabel }: Props) {
  const chips: string[] = []
  if (filters.localities.length) {
    const names = [...new Set(filters.localities.map((l) => `${l.locality}, ${l.city}`))]
    chips.push(names.length > 3 ? `${names.slice(0, 3).join(' · ')} +${names.length - 3}` : names.join(' · '))
  } else if (filters.cities.length) {
    chips.push(filters.cities.join(', '))
  }
  const bhk = formatRange(filters.bedrooms, (v) => `${v}`)
  if (bhk) chips.push(`${bhk} BHK`)
  const price = formatRange(filters.price_inr, formatInrShort)
  if (price) chips.push(price)
  const area = formatRange(filters.area_sqft, (v) => `${formatNumber(v)} sq ft`)
  if (area) chips.push(area)
  if (filters.resale !== null) chips.push(filters.resale ? 'Resale' : 'New')
  for (const key of filters.amenities) chips.push(amenityLabel(key))

  const warnings: string[] = []
  if (filters.unmatched_localities.length) {
    warnings.push(`Not found in data: ${filters.unmatched_localities.join(', ')}`)
  }
  if (filters.relaxed_amenities.length) {
    warnings.push(
      `Can't filter by ${filters.relaxed_amenities.map(amenityLabel).join(', ')}: not recorded for these listings`,
    )
  }
  if (filters.unsupported_places.length) {
    warnings.push(`Not covered: ${filters.unsupported_places.join(', ')}`)
  }

  if (!chips.length && !warnings.length) return null
  return (
    <div className="filter-chips" aria-label="Filters used for this answer">
      {chips.length > 0 && <span className="filter-label">Searched</span>}
      {chips.map((chip) => (
        <span key={chip} className="filter-chip">
          {chip}
        </span>
      ))}
      {warnings.map((warning) => (
        <span key={warning} className="filter-chip warning" role="note">
          ⚠ {warning}
        </span>
      ))}
    </div>
  )
}
