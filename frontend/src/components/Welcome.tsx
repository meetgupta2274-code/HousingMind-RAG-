import type { MetaResponse } from '../api/types'
import { formatNumber } from '../lib/format'

const FALLBACK_EXAMPLES = [
  'What is the median price of a 2 BHK in Chennai?',
  'Which localities in Hyderabad have the cheapest 3 BHK homes?',
  'Show 3 BHK flats in Powai under 3 crore',
  'Compare price per sq ft across all cities',
]
const EMOJI = ['💰', '🏙️', '🛋️', '📐', '🏷️', '🏋️']

interface Props {
  meta: MetaResponse | null
  disabled: boolean
  onAsk: (question: string) => void
}

export function Welcome({ meta, disabled, onAsk }: Props) {
  const examples = meta?.example_questions.length ? meta.example_questions : FALLBACK_EXAMPLES
  return (
    <section className="welcome-screen" aria-labelledby="welcome-title">
      <div className="welcome-icon" aria-hidden="true">
        🏡
      </div>
      <div>
        <h1 id="welcome-title" className="welcome-title">
          Ask about Indian home prices
        </h1>
        <p className="welcome-subtitle">
          Every number is computed from real listings, and every answer shows the filters it used
          and the homes it is based on.
        </p>
      </div>

      {meta && (
        <ul className="welcome-stats" aria-label="What the data covers">
          <li className="stat-chip">
            <span aria-hidden="true">🗃️</span> {formatNumber(meta.listings)} listings
          </li>
          {meta.cities.map((city) => (
            <li key={city.name} className="stat-chip">
              {city.name} <span className="stat-count">{formatNumber(city.listings)}</span>
            </li>
          ))}
          <li className="stat-chip">
            <span aria-hidden="true">📅</span> {meta.data_year} data
          </li>
        </ul>
      )}

      <p className="suggested-title">Try asking</p>
      <div className="suggested-grid">
        {examples.map((question, index) => (
          <button
            key={question}
            type="button"
            className="suggestion-card"
            onClick={() => onAsk(question)}
            disabled={disabled}
          >
            <span className="suggestion-emoji" aria-hidden="true">
              {EMOJI[index % EMOJI.length]}
            </span>
            <span className="suggestion-text">{question}</span>
          </button>
        ))}
      </div>

      {meta && (
        <p className="fine-print">
          Asking prices from {meta.data_year} listings ({meta.source}, {meta.license}). Not
          financial advice.
        </p>
      )}
    </section>
  )
}
