import { describe, expect, it } from 'vitest'

import { sseBody } from '../test/fixtures'
import { parseSse, type SseMessage } from './sse'

async function collect(text: string, chunkSize?: number): Promise<SseMessage[]> {
  const out: SseMessage[] = []
  for await (const message of parseSse(sseBody(text, chunkSize))) out.push(message)
  return out
}

describe('parseSse', () => {
  it('parses events split across arbitrary chunks', async () => {
    const text = 'event: token\ndata: {"text":"hi"}\n\nevent: done\ndata: {}\n\n'
    for (const size of [1, 3, 5, 100]) {
      expect(await collect(text, size)).toEqual([
        { event: 'token', data: '{"text":"hi"}' },
        { event: 'done', data: '{}' },
      ])
    }
  })

  it('handles CRLF line endings (sse-starlette sends them)', async () => {
    expect(await collect('event: a\r\ndata: 1\r\n\r\n')).toEqual([{ event: 'a', data: '1' }])
  })

  it('ignores comments such as keep-alive pings', async () => {
    const text = ': ping - 2026-12-21\r\n\r\nevent: a\r\ndata: 1\r\n\r\n'
    expect(await collect(text)).toEqual([{ event: 'a', data: '1' }])
  })

  it('joins multi-line data and defaults the event name', async () => {
    expect(await collect('data: line 1\ndata: line 2\n\n')).toEqual([
      { event: 'message', data: 'line 1\nline 2' },
    ])
  })

  it('delivers a last event that has no trailing blank line', async () => {
    expect(await collect('event: done\ndata: {}')).toEqual([{ event: 'done', data: '{}' }])
  })
})
