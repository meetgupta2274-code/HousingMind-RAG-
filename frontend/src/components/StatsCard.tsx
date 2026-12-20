import type { StatsResult } from '../api/types'
import { formatInr, formatInrShort, formatNumber } from '../lib/format'

const GROUP_TITLE = { city: 'By city', locality: 'By locality', bedrooms: 'By size', none: '' }

/** The exact numbers behind the answer, over every matching listing. */
export function StatsCard({ stats }: { stats: StatsResult }) {
  const s = stats.overall
  if (s.count === 0) {
    return <p className="stats-empty">No listings match these filters.</p>
  }
  return (
    <section className="stats-card" aria-label="Statistics">
      <dl className="stats-grid">
        <div>
          <dt>Listings</dt>
          <dd>{formatNumber(s.count)}</dd>
        </div>
        <div>
          <dt>Median price</dt>
          <dd>{formatInr(s.price_median)}</dd>
        </div>
        <div>
          <dt>Average price</dt>
          <dd>{formatInr(s.price_mean)}</dd>
        </div>
        <div>
          <dt>Middle 50%</dt>
          <dd>
            {formatInrShort(s.price_p25)} – {formatInrShort(s.price_p75)}
          </dd>
        </div>
        <div>
          <dt>Median ₹ / sq ft</dt>
          <dd>₹{formatNumber(s.price_per_sqft_median)}</dd>
        </div>
        <div>
          <dt>Median size</dt>
          <dd>{formatNumber(s.area_median)} sq ft</dd>
        </div>
      </dl>

      {stats.groups.length > 0 && (
        <div className="stats-table-wrap">
          <table className="stats-table">
            <caption>
              {GROUP_TITLE[stats.group_by]}
              {stats.groups_total > stats.groups.length &&
                ` (top ${stats.groups.length} of ${stats.groups_total})`}
            </caption>
            <thead>
              <tr>
                <th scope="col">{stats.group_by === 'bedrooms' ? 'Size' : 'Name'}</th>
                <th scope="col">Listings</th>
                <th scope="col">Median price</th>
                <th scope="col">Median ₹/sq ft</th>
              </tr>
            </thead>
            <tbody>
              {stats.groups.map((g) => (
                <tr key={g.group}>
                  <th scope="row">{g.group.replace(/^[^/]+ \/ /, '')}</th>
                  <td>{formatNumber(g.count)}</td>
                  <td>{formatInrShort(g.price_median)}</td>
                  <td>₹{formatNumber(g.price_per_sqft_median)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
