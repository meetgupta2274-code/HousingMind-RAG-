import { describe, expect, it, vi } from 'vitest'

import { happyStream, jsonResponse, sseEvents, streamResponse } from '../test/fixtures'
import { ApiError, streamQuery, type StreamHandlers } from './client'

function handlers() {
  const calls: string[] = []
  const h: StreamHandlers = {
    onFilters: () => calls.push('filters'),
    onStats: () => calls.push('stats'),
    onSources: () => calls.push('sources'),
    onToken: (t) => calls.push(`token:${t}`),
    onDone: () => calls.push('done'),
  }
  return { h, calls }
}

describe('streamQuery', () => {
  it('dispatches events in order', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse(happyStream)))
    const { h, calls } = handlers()
    await streamQuery('q', h)
    expect(calls[0]).toBe('filters')
    expect(calls.filter((c) => c.startsWith('token')).length).toBe(2)
    expect(calls.at(-1)).toBe('done')
  })

  it('sends the question as JSON', async () => {
    const fetchMock = vi.fn().mockResolvedValue(streamResponse(happyStream))
    vi.stubGlobal('fetch', fetchMock)
    await streamQuery('3 bhk in Powai', handlers().h)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toMatch(/\/api\/v1\/query\/stream$/)
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({ question: '3 bhk in Powai' })
  })

  it('turns the error envelope into a friendly, retryable ApiError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        jsonResponse({ error: { code: 'llm_rate_limited', message: 'x', request_id: 'r1' } }, 429),
      ),
    )
    const error = await streamQuery('q', handlers().h).catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).message).toMatch(/busy/)
    expect((error as ApiError).retryable).toBe(true)
    expect((error as ApiError).requestId).toBe('r1')
  })

  it('validation errors are not retryable', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse({ error: { code: 'validation_error', message: 'x' } }, 422)),
    )
    const error = (await streamQuery('q', handlers().h).catch((e: unknown) => e)) as ApiError
    expect(error.retryable).toBe(false)
  })

  it('reports an error event sent mid-stream', async () => {
    const body = sseEvents([
      ['filters', {}],
      ['error', { code: 'llm_error', message: 'The AI service failed.', request_id: 'r2' }],
    ])
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse(body)))
    const error = (await streamQuery('q', handlers().h).catch((e: unknown) => e)) as ApiError
    expect(error.code).toBe('llm_error')
    expect(error.requestId).toBe('r2')
  })

  it('a stream that ends without "done" is an error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(streamResponse(sseEvents([['token', { text: 'a' }]]))))
    const error = (await streamQuery('q', handlers().h).catch((e: unknown) => e)) as ApiError
    expect(error.code).toBe('incomplete')
  })

  it('network failures become a friendly error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    const error = (await streamQuery('q', handlers().h).catch((e: unknown) => e)) as ApiError
    expect(error.code).toBe('network')
    expect(error.retryable).toBe(true)
  })
})
