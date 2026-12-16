import { useEffect, useState, type ReactNode } from 'react'
import { Link, NavLink } from 'react-router-dom'
import {
  Activity,
  Bell,
  Cpu,
  LayoutDashboard,
  Moon,
  Sun,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { useTheme } from '../context/ThemeContext'
import { useAlerts } from '../context/AlertContext'

export function Layout({ children }: { children: ReactNode }) {
  const { theme, toggleTheme } = useTheme()
  const { wsConnected, pendingCount, soundEnabled, toggleSound, toasts, dismissToast } = useAlerts()
  const [clock, setClock] = useState(() => new Date().toLocaleTimeString('vi-VN'))

  useEffect(() => {
    const t = window.setInterval(() => {
      setClock(new Date().toLocaleTimeString('vi-VN'))
    }, 1000)
    return () => window.clearInterval(t)
  }, [])

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium transition-colors ${
      isActive
        ? 'bg-cyan-500/15 text-cyan-600 dark:text-cyan-400 ring-1 ring-cyan-500/30'
        : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800/70'
    }`

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 transition-colors">
      {/* Top Clinical Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/90 dark:bg-slate-900/90 backdrop-blur-md">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          {/* Brand */}
          <Link to="/" className="flex items-center gap-3 shrink-0 group">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center text-white shadow-sm shadow-cyan-500/30">
              <Activity className="w-5 h-5" />
            </div>
            <div className="leading-tight">
              <div className="font-bold text-sm sm:text-base tracking-tight flex items-center gap-1.5">
                <span>ICU Sepsis</span>
                <span className="text-cyan-600 dark:text-cyan-400 font-semibold">Monitor</span>
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 hidden sm:block">
                Cảnh báo sớm nhiễm khuẩn huyết · T+6h
              </div>
            </div>
          </Link>

          {/* Navigation */}
          <nav className="flex items-center gap-1 sm:gap-2">
            <NavLink to="/" end className={navLinkClass}>
              <LayoutDashboard className="w-4 h-4" />
              <span>Bệnh nhân</span>
            </NavLink>
            <NavLink to="/alerts" className={navLinkClass}>
              <Bell className="w-4 h-4" />
              <span>Cảnh báo</span>
              {pendingCount > 0 && (
                <span className="ml-0.5 inline-flex items-center justify-center min-w-[20px] h-5 px-1.5 rounded-full text-[11px] font-bold bg-rose-500 text-white">
                  {pendingCount}
                </span>
              )}
            </NavLink>
            <NavLink to="/system" className={navLinkClass}>
              <Cpu className="w-4 h-4" />
              <span className="hidden md:inline">Hệ thống</span>
            </NavLink>
          </nav>

          {/* Right Utilities */}
          <div className="flex items-center gap-2 sm:gap-3">
            {/* WebSocket Status Pill */}
            <div
              title={wsConnected ? 'WebSocket realtime đang kết nối' : 'Đang kết nối lại WebSocket'}
              className={`hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
                wsConnected
                  ? 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/30'
                  : 'bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/30'
              }`}
            >
              {wsConnected ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
              <span>{wsConnected ? 'Realtime' : 'Reconnecting'}</span>
            </div>

            {/* Sound Toggle */}
            <button
              type="button"
              onClick={toggleSound}
              title={soundEnabled ? 'Tắt âm thanh cảnh báo' : 'Bật âm thanh cảnh báo'}
              className="p-2 rounded-lg text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100 transition-colors"
            >
              {soundEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
            </button>

            {/* Dark/Light Toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              title={theme === 'dark' ? 'Chuyển sang giao diện Sáng' : 'Chuyển sang giao diện Tối ICU'}
              className="p-2 rounded-lg text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100 transition-colors"
            >
              {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>

            {/* Clock */}
            <div className="hidden lg:block font-mono text-xs font-medium text-slate-500 dark:text-slate-400 pl-2 border-l border-slate-200 dark:border-slate-800 tabular-nums">
              {clock}
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">{children}</main>

      {/* Global Toast Container */}
      <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2.5 max-w-sm w-full pointer-events-none">
        {toasts.map((toast) => (
          <div
            key={toast.id}
            className={`pointer-events-auto rounded-xl border p-4 shadow-xl backdrop-blur-md flex items-start gap-3 transition-all ${
              toast.variant === 'critical'
                ? 'bg-rose-950/95 border-rose-500/60 text-rose-50 animate-critical-pulse'
                : toast.variant === 'success'
                  ? 'bg-emerald-950/95 border-emerald-500/50 text-emerald-50'
                  : 'bg-slate-900/95 border-slate-700 text-slate-100'
            }`}
          >
            <div className="flex-1 min-w-0">
              <div className="text-sm font-semibold">{toast.title}</div>
              <div className="text-xs opacity-85 mt-0.5">{toast.body}</div>
              {toast.patientId && (
                <Link
                  to={`/patients/${toast.patientId}`}
                  onClick={() => dismissToast(toast.id)}
                  className="inline-block mt-2 text-xs font-semibold underline underline-offset-2 text-rose-200 hover:text-white"
                >
                  Xem chi tiết bệnh nhân →
                </Link>
              )}
            </div>
            <button
              type="button"
              onClick={() => dismissToast(toast.id)}
              className="p-1 rounded-md hover:bg-white/10 transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        ))}
      </div>
    </div>
  )
}
