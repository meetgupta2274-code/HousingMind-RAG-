import { parseSse } from './sse'
import type {
  ApiErrorBody,
  AppliedFilters,
  DoneEvent,
  MetaResponse,
  SourceListing,
  StatsResult,
} from './types'

const API_URL = (import.meta.env.VITE_API_URL ?? 'http://localhost:8000').replace(/\/+$/, '')
export const API_BASE = `${API_URL}/api/v1`

export const MAX_QUESTION_LENGTH = 500

/** An error the UI can show as-is. `retryable` drives the "Try again" button. */
export class ApiError extends Error {
  readonly code: string
  readonly status: number | null
  readonly requestId: string | null

  constructor(message: string, code: string, status: number | null, requestId: string | null) {
    super(message)
    this.name = 'ApiError'
    this.code = code
    this.status = status
    this.requestId = requestId
  }

  get retryable(): boolean {
    return this.status === null || this.status === 429 || this.status >= 500
  }
}

const FRIENDLY: Record<string, string> = {
  network: "Can't reach the server. Check your connection and try again.",
  llm_rate_limited: 'The AI service is busy right now. Please try again in a few seconds.',
  rate_limited: "You're asking a little too fast. Please wait a few seconds and try again.",
  payload_too_large: 'That question is too long. Please shorten it.',
  service_unavailable: 'The service is starting up. Please try again in a moment.',
  validation_error: 'Please ask a question between 3 and 500 characters.',
}

async function toApiError(response: Response): Promise<ApiError> {
  const requestId = response.headers.get('X-Request-ID')
  try {
    const body = (await response.json()) as { error?: ApiErrorBody }
    const error = body.error
    if (error) {
      return new ApiError(
        FRIENDLY[error.code] ?? error.message,
        error.code,
        response.status,
        error.request_id ?? requestId,
      )
    }
  } catch {
    // not our JSON envelope (e.g. a proxy error page)
  }
  return new ApiError(`Request failed (${response.status}).`, 'http_error', response.status, requestId)
}

function networkError(cause: unknown): ApiError {
  const error = new ApiError(FRIENDLY.network ?? 'Network error', 'network', null, null)
  error.cause = cause
  return error
}

export async function fetchMeta(signal?: AbortSignal): Promise<MetaResponse> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}/meta`, { signal })
  } catch (cause) {
    throw networkError(cause)
  }
  if (!response.ok) throw await toApiError(response)
  return (await response.json()) as MetaResponse
}

export interface StreamHandlers {
  onFilters: (filters: AppliedFilters) => void
  onStats: (stats: StatsResult | null) => void
  onSources: (sources: SourceListing[]) => void
  onToken: (text: string) => void
  onDone: (done: DoneEvent) => void
}

/**
 * POST the question and dispatch the server-sent events as they arrive.
 * Resolves when the stream ends; rejects with ApiError on any failure.
 * Abort with `signal` (the promise then rejects with an AbortError).
 */
export async function streamQuery(
  question: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}/query/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ question }),
      signal,
    })
  } catch (cause) {
    if (signal?.aborted) throw cause
    throw networkError(cause)
  }
  if (!response.ok) throw await toApiError(response)
  if (!response.body) throw new ApiError('Empty response from server.', 'empty', response.status, null)

  const requestId = response.headers.get('X-Request-ID')
  let finished = false
  try {
    for await (const message of parseSse(response.body)) {
      const data: unknown = JSON.parse(message.data)
      switch (message.event) {
        case 'filters':
          handlers.onFilters(data as AppliedFilters)
          break
        case 'stats':
          handlers.onStats(data as StatsResult | null)
          break
        case 'sources':
          handlers.onSources(data as SourceListing[])
          break
        case 'token':
          handlers.onToken((data as { text: string }).text)
          break
        case 'done':
          finished = true
          handlers.onDone(data as DoneEvent)
          break
        case 'error': {
          const error = data as ApiErrorBody
          throw new ApiError(
            FRIENDLY[error.code] ?? error.message,
            error.code,
            error.code === 'llm_rate_limited' || error.code === 'rate_limited' ? 429 : 502,
            error.request_id ?? requestId,
          )
        }
        default:
          break // unknown events are ignored, so the server can add new ones safely
      }
    }
  } catch (cause) {
    if (cause instanceof ApiError || signal?.aborted) throw cause
    throw networkError(cause)
  }
  if (!finished) {
    throw new ApiError('The answer was cut off. Please try again.', 'incomplete', null, requestId)
  }
}
