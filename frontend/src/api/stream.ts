import { fetchRunEvents, getSessionToken } from './client'
import type { ConnectionState, TraceEvent } from './types'

export interface StreamHandlers {
  onEvent: (event: TraceEvent) => void
  onConnectionChange: (state: ConnectionState) => void
}

export function connectRunStream(
  runId: string,
  getLastSeq: () => number,
  handlers: StreamHandlers,
): () => void {
  let closed = false
  let ws: WebSocket | null = null
  let reconnectTimer: number | null = null
  let fetchingGap = false

  const fillGap = async () => {
    if (closed || fetchingGap) return
    fetchingGap = true
    try {
      while (!closed) {
        const after = getLastSeq()
        const batch = await fetchRunEvents(runId, after, 500)
        if (batch.length === 0) break
        for (const ev of batch) {
          if (!closed) handlers.onEvent(ev)
        }
        if (batch.length < 500) break
      }
    } catch {
      // ignore transient poll failure; socket retry will recover
    } finally {
      fetchingGap = false
    }
  }

  const openSocket = () => {
    if (closed) return
    handlers.onConnectionChange(ws ? 'reconnecting' : 'connecting')
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const after = getLastSeq()
    const url = `${proto}//${window.location.host}/api/v1/runs/${encodeURIComponent(runId)}/stream?after=${after}`
    const token = getSessionToken()
    const subprotocols = token ? [`rexdbg-token.${token}`] : undefined
    const socket = new WebSocket(url, subprotocols)
    ws = socket

    socket.onopen = () => {
      if (closed) {
        socket.close()
        return
      }
      handlers.onConnectionChange('connected')
    }

    socket.onmessage = (msg) => {
      if (closed) return
      let parsed: TraceEvent | null = null
      try {
        parsed = JSON.parse(String(msg.data)) as TraceEvent
      } catch {
        return
      }
      if (!parsed || typeof parsed.seq !== 'number' || typeof parsed.run_id !== 'string') {
        return
      }
      const expected = getLastSeq() + 1
      if (parsed.seq > expected) {
        void fillGap()
        return
      }
      handlers.onEvent(parsed)
    }

    socket.onclose = () => {
      if (closed) {
        handlers.onConnectionChange('disconnected')
        return
      }
      // Never infer run failure from socket close; reconnect from last committed seq
      handlers.onConnectionChange('reconnecting')
      void fillGap()
      reconnectTimer = window.setTimeout(openSocket, 800)
    }

    socket.onerror = () => {
      socket.close()
    }
  }

  openSocket()

  return () => {
    closed = true
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer)
    }
    if (ws) {
      ws.close()
      ws = null
    }
    handlers.onConnectionChange('disconnected')
  }
}
