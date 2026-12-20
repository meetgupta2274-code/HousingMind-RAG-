import type { SourceListing } from '../api/types'
import { sourceElementId } from '../lib/citations'
import { formatInr, formatNumber } from '../lib/format'

interface Props {
  messageId: string
  sources: SourceListing[]
  highlighted: number | null
  amenityLabel: (key: string) => string
}

export function SourceCards({ messageId, sources, highlighted, amenityLabel }: Props) {
  if (!sources.length) return null
  return (
    <section className="sources" aria-label="Listings used for this answer">
      <h3 className="sources-label">Listings behind this answer</h3>
      <ol className="source-grid">
        {sources.map((s) => (
          <li
            key={s.listing_id}
            id={sourceElementId(messageId, s.ref)}
            className={`source-card ${highlighted === s.ref ? 'highlight' : ''}`}
          >
            <span className="source-ref" aria-label={`Listing ${s.ref}`}>
              {s.ref}
            </span>
            <div className="source-price">{formatInr(s.price_inr)}</div>
            <div className="source-title">
              {s.bedrooms} BHK · {s.locality}, {s.city}
            </div>
            <div className="source-meta">
              {formatNumber(s.area_sqft)} sq ft · ₹{formatNumber(s.price_per_sqft)}/sq ft ·{' '}
              {s.resale ? 'Resale' : 'New'}
            </div>
            {s.amenities.length > 0 && (
              <div className="source-amenities">
                {s.amenities.slice(0, 4).map(amenityLabel).join(' · ')}
                {s.amenities.length > 4 && ` +${s.amenities.length - 4}`}
              </div>
            )}
          </li>
        ))}
      </ol>
    </section>
  )
}
