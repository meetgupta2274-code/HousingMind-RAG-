import { afterEach, describe, expect, it, vi } from 'vitest'

import { happyStream, streamResponse } from '../test/fixtures'
import { sha256Hex } from './payloadHash'

const noop = () => undefined
const handlers = { onFilters: noop, onStats: noop, onSources: noop, onToken: noop, onDone: noop }

describe('sha256Hex', () => {
  it('matches the standard SHA-256 test vector', async () => {
    expect(await sha256Hex('abc')).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    )
  })

  it('returns null without Web Crypto (non-HTTPS pages)', async () => {
    vi.stubGlobal('crypto', undefined)
    expect(await sha256Hex('abc')).toBeNull()
  })
})

describe('POST body hash header', () => {
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
    vi.resetModules()
  })

  it('is sent when the API is on the same origin (CloudFront -> Lambda)', async () => {
    vi.stubEnv('VITE_API_URL', '')
    vi.resetModules()
    const { streamQuery } = await import('./client')
    const fetchMock = vi.fn().mockResolvedValue(streamResponse(happyStream))
    vi.stubGlobal('fetch', fetchMock)
    await streamQuery('3 bhk in Powai', handlers)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/v1/query/stream')
    const headers = init.headers as Record<string, string>
    expect(headers['x-amz-content-sha256']).toBe(await sha256Hex(init.body as string))
  })

  it('is not sent to a cross-origin API (local dev), so CORS stays simple', async () => {
    vi.stubEnv('VITE_API_URL', 'http://localhost:8000')
    vi.resetModules()
    const { streamQuery } = await import('./client')
    const fetchMock = vi.fn().mockResolvedValue(streamResponse(happyStream))
    vi.stubGlobal('fetch', fetchMock)
    await streamQuery('q', handlers)
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(init.headers as Record<string, string>).not.toHaveProperty('x-amz-content-sha256')
  })
})
