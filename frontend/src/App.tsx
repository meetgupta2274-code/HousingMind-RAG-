import { useCallback, useEffect, useMemo, useRef } from 'react'

import { Composer } from './components/Composer'
import { Header } from './components/Header'
import { AssistantBubble, UserBubble } from './components/Messages'
import { Welcome } from './components/Welcome'
import { useChat } from './hooks/useChat'
import { useMeta } from './hooks/useMeta'

export default function App() {
  const { meta, status, reload } = useMeta()
  const { messages, busy, send, stop, retry, clear } = useChat()
  const bottom = useRef<HTMLDivElement>(null)

  const labels = useMemo(
    () => new Map(meta?.amenities.map((a) => [a.key, a.label]) ?? []),
    [meta],
  )
  const amenityLabel = useCallback(
    (key: string) => labels.get(key) ?? key.replaceAll('_', ' '),
    [labels],
  )

  // follow the answer as it streams in
  const last = messages.at(-1)
  const lastLength = last?.role === 'assistant' ? last.text.length + last.sources.length : 0
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, lastLength])

  const ready = status === 'ready'
  const placeholder = ready
    ? 'Ask about prices, localities, BHK, budgets…'
    : status === 'connecting'
      ? 'Connecting to the server…'
      : 'The server is offline. Retry from the top bar.'

  return (
    <>
      <div className="bg-orbs" aria-hidden="true">
        <div className="orb orb-1" />
        <div className="orb orb-2" />
        <div className="orb orb-3" />
      </div>

      <div className="app-container">
        <Header
          status={status}
          canClear={messages.length > 0}
          onClear={clear}
          onReconnect={reload}
        />

        <main className="chat-area" aria-live="polite" aria-relevant="additions">
          {messages.length === 0 ? (
            <Welcome meta={meta} disabled={!ready || busy} onAsk={send} />
          ) : (
            messages.map((message) =>
              message.role === 'user' ? (
                <UserBubble key={message.id} message={message} />
              ) : (
                <AssistantBubble
                  key={message.id}
                  message={message}
                  amenityLabel={amenityLabel}
                  onRetry={retry}
                />
              ),
            )
          )}
          <div ref={bottom} />
        </main>

        <Composer
          busy={busy}
          disabled={!ready}
          placeholder={placeholder}
          onSend={send}
          onStop={stop}
        />
      </div>
    </>
  )
}
