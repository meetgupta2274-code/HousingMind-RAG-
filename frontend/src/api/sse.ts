// Minimal Server-Sent Events parser over a fetch() body.
// EventSource cannot send a POST body, so the stream is read by hand.
// Spec: https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation

export interface SseMessage {
  event: string
  data: string
}

export async function* parseSse(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<SseMessage, void, undefined> {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  let event = ''
  let data: string[] = []

  const flush = (): SseMessage | null => {
    const message = data.length ? { event: event || 'message', data: data.join('\n') } : null
    event = ''
    data = []
    return message
  }

  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += value
      // keep the last (possibly incomplete) line in the buffer
      const lines = buffer.split(/\r\n|\r|\n/)
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        if (line === '') {
          const message = flush()
          if (message) yield message
        } else if (line.startsWith(':')) {
          // comment, e.g. keep-alive ping
        } else {
          const colon = line.indexOf(':')
          const field = colon === -1 ? line : line.slice(0, colon)
          let value = colon === -1 ? '' : line.slice(colon + 1)
          if (value.startsWith(' ')) value = value.slice(1)
          if (field === 'event') event = value
          else if (field === 'data') data.push(value)
        }
      }
    }
    if (buffer) {
      // stream ended without a final blank line
      const colon = buffer.indexOf(':')
      if (buffer.slice(0, colon) === 'data') data.push(buffer.slice(colon + 1).trimStart())
    }
    const last = flush()
    if (last) yield last
  } finally {
    reader.releaseLock()
  }
}
