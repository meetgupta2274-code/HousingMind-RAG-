import { useCallback, useMemo, useState } from 'react'

import type { AssistantMessage, UserMessage } from '../hooks/useChat'
import { sourceElementId } from '../lib/citations'
import { formatSeconds } from '../lib/format'
import { Answer } from './Answer'
import { FilterChips } from './FilterChips'
import { SourceCards } from './SourceCards'
import { StatsCard } from './StatsCard'

const time = (ms: number) =>
  new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

export function UserBubble({ message }: { message: UserMessage }) {
  return (
    <article className="message-wrapper user" aria-label="Your question">
      <div className="message-header">
        <span className="message-name">You</span>
        <span className="message-time">{time(message.createdAt)}</span>
      </div>
      <div className="message-bubble user">{message.text}</div>
    </article>
  )
}

interface AssistantProps {
  message: AssistantMessage
  amenityLabel: (key: string) => string
  onRetry: (id: string) => void
}

export function AssistantBubble({ message, amenityLabel, onRetry }: AssistantProps) {
  const [highlighted, setHighlighted] = useState<number | null>(null)
  const refs = useMemo(() => new Set(message.sources.map((s) => s.ref)), [message.sources])

  const onCite = useCallback(
    (ref: number) => {
      setHighlighted(ref)
      document
        .getElementById(sourceElementId(message.id, ref))
        ?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
      window.setTimeout(() => setHighlighted((current) => (current === ref ? null : current)), 1600)
    },
    [message.id],
  )

  const thinking = message.status === 'thinking'
  const showStats =
    message.stats !== null && message.filters !== null && message.filters.intent !== 'out_of_scope'

  return (
    <article className="message-wrapper assistant" aria-label="Answer" aria-busy={thinking}>
      <div className="message-header">
        <div className="message-avatar ai-avatar" aria-hidden="true">
          🏠
        </div>
        <span className="message-name">HousingMind</span>
        <span className="message-time">{time(message.createdAt)}</span>
      </div>

      <div className={`message-bubble assistant ${message.status === 'error' ? 'error-bubble' : ''}`}>
        {message.filters && <FilterChips filters={message.filters} amenityLabel={amenityLabel} />}

        {thinking && (
          <div className="typing" role="status">
            <span className="typing-dot" />
            <span className="typing-dot" />
            <span className="typing-dot" />
            <span className="visually-hidden">Looking at the data…</span>
          </div>
        )}

        {message.text && <Answer text={message.text} refs={refs} onCite={onCite} />}

        {message.status === 'stopped' && <p className="answer-note">Stopped.</p>}

        {message.status === 'error' && message.error && (
          <div className="answer-error" role="alert">
            <p>{message.error.message}</p>
            <div className="answer-error-actions">
              {message.error.retryable && (
                <button type="button" className="clear-btn" onClick={() => onRetry(message.id)}>
                  Try again
                </button>
              )}
              {message.error.requestId && (
                <span className="request-id">Ref: {message.error.requestId.slice(0, 12)}</span>
              )}
            </div>
          </div>
        )}

        {showStats && message.stats && <StatsCard stats={message.stats} />}

        <SourceCards
          messageId={message.id}
          sources={message.sources}
          highlighted={highlighted}
          amenityLabel={amenityLabel}
        />

        {message.done && (
          <p className="answer-footer">
            {message.done.cached
              ? 'Answered instantly (same question asked before)'
              : `Answered in ${formatSeconds(message.done.timings.total_ms)}`}{' '}
            · 2020 listing data
          </p>
        )}
      </div>
    </article>
  )
}
