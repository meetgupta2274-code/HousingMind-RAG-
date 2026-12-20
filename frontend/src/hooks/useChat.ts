import { useCallback, useEffect, useRef, useState } from 'react'

import { ApiError, streamQuery } from '../api/client'
import type { AppliedFilters, DoneEvent, SourceListing, StatsResult } from '../api/types'

export interface UserMessage {
  id: string
  role: 'user'
  text: string
  createdAt: number
}

export type AssistantStatus = 'thinking' | 'streaming' | 'done' | 'stopped' | 'error'

export interface AssistantMessage {
  id: string
  role: 'assistant'
  question: string
  status: AssistantStatus
  text: string
  filters: AppliedFilters | null
  stats: StatsResult | null
  sources: SourceListing[]
  done: DoneEvent | null
  error: { message: string; code: string; requestId: string | null; retryable: boolean } | null
  createdAt: number
}

export type ChatMessage = UserMessage | AssistantMessage

let counter = 0
const newId = (prefix: string) => `${prefix}-${Date.now().toString(36)}-${(counter++).toString(36)}`

export interface UseChat {
  messages: ChatMessage[]
  busy: boolean
  send: (question: string) => void
  stop: () => void
  retry: (assistantId: string) => void
  clear: () => void
}

export function useChat(): UseChat {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [busy, setBusy] = useState(false)
  const controller = useRef<AbortController | null>(null)
  const latest = useRef<ChatMessage[]>([])

  useEffect(() => {
    latest.current = messages
  }, [messages])

  // stop any running stream when the component goes away
  useEffect(() => () => controller.current?.abort(), [])

  const patch = useCallback(
    (id: string, update: (m: AssistantMessage) => Partial<AssistantMessage>) =>
      setMessages((all) =>
        all.map((m) => (m.id === id && m.role === 'assistant' ? { ...m, ...update(m) } : m)),
      ),
    [],
  )

  const run = useCallback(
    async (assistantId: string, question: string) => {
      controller.current?.abort()
      const abort = new AbortController()
      controller.current = abort
      setBusy(true)
      try {
        await streamQuery(
          question,
          {
            onFilters: (filters) => patch(assistantId, () => ({ filters })),
            onStats: (stats) => patch(assistantId, () => ({ stats })),
            onSources: (sources) => patch(assistantId, () => ({ sources })),
            onToken: (token) =>
              patch(assistantId, (m) => ({ text: m.text + token, status: 'streaming' })),
            onDone: (done) => patch(assistantId, () => ({ done, status: 'done' })),
          },
          abort.signal,
        )
      } catch (cause) {
        if (abort.signal.aborted) {
          patch(assistantId, () => ({ status: 'stopped' }))
        } else {
          const error =
            cause instanceof ApiError
              ? cause
              : new ApiError('Something went wrong. Please try again.', 'unknown', null, null)
          patch(assistantId, () => ({
            status: 'error',
            error: {
              message: error.message,
              code: error.code,
              requestId: error.requestId,
              retryable: error.retryable,
            },
          }))
        }
      } finally {
        if (controller.current === abort) {
          controller.current = null
          setBusy(false)
        }
      }
    },
    [patch],
  )

  const send = useCallback(
    (raw: string) => {
      const question = raw.trim()
      if (!question) return
      const now = Date.now()
      const assistant: AssistantMessage = {
        id: newId('a'),
        role: 'assistant',
        question,
        status: 'thinking',
        text: '',
        filters: null,
        stats: null,
        sources: [],
        done: null,
        error: null,
        createdAt: now,
      }
      setMessages((all) => [
        ...all,
        { id: newId('u'), role: 'user', text: question, createdAt: now },
        assistant,
      ])
      void run(assistant.id, question)
    },
    [run],
  )

  const retry = useCallback(
    (assistantId: string) => {
      const target = latest.current.find(
        (m): m is AssistantMessage => m.id === assistantId && m.role === 'assistant',
      )
      if (!target) return
      patch(assistantId, () => ({
        status: 'thinking',
        text: '',
        filters: null,
        stats: null,
        sources: [],
        done: null,
        error: null,
      }))
      void run(assistantId, target.question)
    },
    [patch, run],
  )

  const stop = useCallback(() => controller.current?.abort(), [])

  const clear = useCallback(() => {
    controller.current?.abort()
    setMessages([])
  }, [])

  return { messages, busy, send, stop, retry, clear }
}
