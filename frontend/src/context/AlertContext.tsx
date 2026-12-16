import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { api } from '../api/client'
import type { WsCriticalAlertPayload } from '../types/icu'

export interface ToastNotice {
  id: string
  title: string
  body: string
  variant: 'critical' | 'success' | 'info'
  patientId?: string
}

interface AlertContextValue {
  wsConnected: boolean
  pendingCount: number
  soundEnabled: boolean
  toggleSound: () => void
  toasts: ToastNotice[]
  dismissToast: (id: string) => void
  pushToast: (toast: Omit<ToastNotice, 'id'>) => void
  refreshPendingCount: () => Promise<void>
  lastAlertEvent: { payload: WsCriticalAlertPayload; receivedAt: number } | null
}

const AlertContext = createContext<AlertContextValue | null>(null)

function playAlertBeep() {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    if (!AudioCtx) return
    const ctx = new AudioCtx()
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.setValueAtTime(880, ctx.currentTime)
    osc.frequency.setValueAtTime(660, ctx.currentTime + 0.14)
    gain.gain.setValueAtTime(0.08, ctx.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.35)
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.start()
    osc.stop(ctx.currentTime + 0.35)
  } catch {
    // Browser autoplay policy may block sound before user interaction
  }
}

export function AlertProvider({ children }: { children: ReactNode }) {
  const [wsConnected, setWsConnected] = useState(false)
  const [pendingCount, setPendingCount] = useState(0)
  const [soundEnabled, setSoundEnabled] = useState<boolean>(() => {
    return localStorage.getItem('icu-sound') !== 'off'
  })
  const [toasts, setToasts] = useState<ToastNotice[]>([])
  const [lastAlertEvent, setLastAlertEvent] = useState<{
    payload: WsCriticalAlertPayload
    receivedAt: number
  } | null>(null)

  const soundRef = useRef(soundEnabled)
  soundRef.current = soundEnabled

  const toggleSound = () => {
    setSoundEnabled((prev) => {
      const next = !prev
      localStorage.setItem('icu-sound', next ? 'on' : 'off')
      return next
    })
  }

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id))
  }, [])

  const pushToast = useCallback(
    (toast: Omit<ToastNotice, 'id'>) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
      setToasts((prev) => [{ ...toast, id }, ...prev].slice(0, 5))
      window.setTimeout(() => dismissToast(id), 6000)
    },
    [dismissToast],
  )

  const refreshPendingCount = useCallback(async () => {
    try {
      const res = await api.getAlertCount()
      setPendingCount(res.pending ?? 0)
    } catch {
      // Ignore transient network errors
    }
  }, [])

  useEffect(() => {
    refreshPendingCount()
    const timer = window.setInterval(refreshPendingCount, 15000)
    return () => window.clearInterval(timer)
  }, [refreshPendingCount])

  useEffect(() => {
    let ws: WebSocket | null = null
    let reconnectTimer: number | null = null
    let closed = false

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const wsUrl = `${protocol}//${window.location.host}/ws/all`

    const connect = () => {
      if (closed) return
      try {
        ws = new WebSocket(wsUrl)
      } catch {
        setWsConnected(false)
        reconnectTimer = window.setTimeout(connect, 5000)
        return
      }

      ws.onopen = () => {
        setWsConnected(true)
      }

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data) as {
            type?: string
            data?: WsCriticalAlertPayload
          }
          if (msg.type === 'CRITICAL_ALERT' && msg.data) {
            const payload = msg.data
            setLastAlertEvent({ payload, receivedAt: Date.now() })
            refreshPendingCount()
            if (soundRef.current) {
              playAlertBeep()
            }
            pushToast({
              title: `Cảnh báo ${payload.risk_level} — ${payload.patient_id}`,
              body: `Nguy cơ Sepsis ${(payload.risk_score * 100).toFixed(1)}% · SOFA ${payload.sofa_score ?? '-'} · NEWS2 ${payload.news2_score ?? '-'}`,
              variant: 'critical',
              patientId: payload.patient_id,
            })
          }
        } catch {
          // Ignore non-JSON keepalive frames
        }
      }

      ws.onclose = () => {
        setWsConnected(false)
        if (!closed) {
          reconnectTimer = window.setTimeout(connect, 4000)
        }
      }

      ws.onerror = () => {
        ws?.close()
      }
    }

    connect()
    return () => {
      closed = true
      if (reconnectTimer) window.clearTimeout(reconnectTimer)
      ws?.close()
    }
  }, [pushToast, refreshPendingCount])

  return (
    <AlertContext.Provider
      value={{
        wsConnected,
        pendingCount,
        soundEnabled,
        toggleSound,
        toasts,
        dismissToast,
        pushToast,
        refreshPendingCount,
        lastAlertEvent,
      }}
    >
      {children}
    </AlertContext.Provider>
  )
}

export function useAlerts() {
  const ctx = useContext(AlertContext)
  if (!ctx) throw new Error('useAlerts must be used inside AlertProvider')
  return ctx
}
