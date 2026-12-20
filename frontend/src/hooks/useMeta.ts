import { useCallback, useEffect, useState } from 'react'

import { fetchMeta } from '../api/client'
import type { MetaResponse } from '../api/types'

export type ConnectionStatus = 'connecting' | 'ready' | 'offline'

/** Loads /meta once, and retries with backoff while the server is waking up (cold starts). */
export function useMeta(): { meta: MetaResponse | null; status: ConnectionStatus; reload: () => void } {
  const [meta, setMeta] = useState<MetaResponse | null>(null)
  const [status, setStatus] = useState<ConnectionStatus>('connecting')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    fetchMeta(abort.signal)
      .then((data) => {
        setMeta(data)
        setStatus('ready')
      })
      .catch(() => {
        if (abort.signal.aborted) return
        setStatus(attempt === 0 ? 'connecting' : 'offline')
        // 2 s, 4 s, 8 s ... up to 30 s: a sleeping free-tier server can take ~a minute
        const delay = Math.min(30_000, 2_000 * 2 ** attempt)
        timer = setTimeout(() => setAttempt((n) => n + 1), delay)
      })
    return () => {
      abort.abort()
      if (timer) clearTimeout(timer)
    }
  }, [attempt])

  const reload = useCallback(() => {
    setStatus('connecting')
    setAttempt((n) => n + 1)
  }, [])

  return { meta, status, reload }
}
