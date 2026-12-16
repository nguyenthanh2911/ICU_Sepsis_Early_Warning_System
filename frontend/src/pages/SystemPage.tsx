import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  ExternalLink,
  RefreshCw,
  Server,
  Wifi,
  XCircle,
} from 'lucide-react'
import { api } from '../api/client'
import { useAlerts } from '../context/AlertContext'
import type { SystemHealthResponse } from '../types/icu'

function formatUptime(sec: number | undefined) {
  if (!sec || sec <= 0) return '—'
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = Math.floor(sec % 60)
  if (h > 0) return `${h}g ${m}p ${s}s`
  if (m > 0) return `${m}p ${s}s`
  return `${s}s`
}

export function SystemPage() {
  const { wsConnected } = useAlerts()
  const [health, setHealth] = useState<SystemHealthResponse | null>(null)
  const [loading, setLoading] = useState(true)

  const loadHealth = useCallback(async () => {
    try {
      const res = await api.getSystemHealth()
      setHealth(res)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadHealth()
    const timer = window.setInterval(loadHealth, 15000)
    return () => window.clearInterval(timer)
  }, [loadHealth])

  const host = window.location.hostname
  const mlOk = health?.ml_service.status === 'ok'
  const alertOk = health?.alert_service.status === 'ok'
  const dbOk = health?.database.status === 'ok'
  const auroc = health?.ml_service.model_auroc ?? 0
  const auprc = health?.ml_service.model_auprc ?? 0
  const utility = health?.ml_service.model_utility ?? 0
  const optThr = health?.ml_service.optimal_threshold ?? 0.55
  const datasetName = health?.ml_service.dataset ?? 'PhysioNet/CinC Challenge 2019'

  const services = [
    {
      name: 'FastAPI ML Service',
      port: ':8001',
      ok: mlOk,
      detail: mlOk
        ? `Model v${health?.ml_service.model_version ?? '?'} · Uptime ${formatUptime(health?.ml_service.uptime_seconds)}`
        : 'Không thể kết nối',
      Icon: Cpu,
    },
    {
      name: 'Alert Service',
      port: ':8002',
      ok: alertOk,
      detail: alertOk ? 'REST + WebSocket Hub hoạt động' : 'Không thể kết nối',
      Icon: Server,
    },
    {
      name: 'WebSocket Realtime',
      port: '/ws/all',
      ok: wsConnected,
      detail: wsConnected ? 'Kênh đẩy cảnh báo đang kết nối' : 'Đang thử kết nối lại',
      Icon: Wifi,
    },
    {
      name: 'PostgreSQL Database',
      port: ':5432',
      ok: dbOk,
      detail: dbOk
        ? `${health?.database.predictions_count.toLocaleString('vi-VN')} predictions · ${health?.database.patients_count} bệnh nhân`
        : 'Lỗi truy vấn DB',
      Icon: Database,
    },
  ]

  const mlopsLinks = [
    { name: 'MLflow Registry', desc: 'Quản lý thí nghiệm & phiên bản mô hình', url: `http://${host}:5000` },
    { name: 'Grafana Dashboard', desc: 'Giám sát latency, throughput & active alerts', url: `http://${host}:3000` },
    { name: 'Prometheus Metrics', desc: 'Truy vấn metrics thời gian thực', url: `http://${host}:9090` },
    { name: 'ML Service API Docs', desc: 'Swagger UI FastAPI (:8001/docs)', url: `http://${host}:8001/docs` },
  ]

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight flex items-center gap-2.5">
            <Activity className="w-6 h-6 text-cyan-500" />
            <span>Tổng quan Hệ thống MLOps</span>
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">
            Trạng thái các microservices, chất lượng mô hình Production và công cụ giám sát
          </p>
        </div>

        <button
          type="button"
          onClick={loadHealth}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Kiểm tra lại</span>
        </button>
      </div>

      {/* Service Health Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {services.map(({ name, port, ok, detail, Icon }) => (
          <div
            key={name}
            className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-3 shadow-sm"
          >
            <div className="flex items-center justify-between">
              <div className="w-9 h-9 rounded-xl bg-cyan-500/10 text-cyan-500 flex items-center justify-center">
                <Icon className="w-4 h-4" />
              </div>
              {ok ? (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-500 bg-emerald-500/10 px-2.5 py-0.5 rounded-full">
                  <CheckCircle2 className="w-3.5 h-3.5" /> Online
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-rose-500 bg-rose-500/10 px-2.5 py-0.5 rounded-full">
                  <XCircle className="w-3.5 h-3.5" /> Offline
                </span>
              )}
            </div>
            <div>
              <div className="font-semibold text-sm flex items-center justify-between">
                <span>{name}</span>
                <span className="font-mono text-[11px] text-slate-400">{port}</span>
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">{detail}</div>
            </div>
          </div>
        ))}
      </div>

      {/* Model & Database Overview */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-4 shadow-sm">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-base">Mô hình Production đang phục vụ</h2>
            <span className="font-mono text-xs font-bold px-2.5 py-1 rounded-lg bg-cyan-500/10 text-cyan-500">
              v{health?.ml_service.model_version ?? '—'}
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-sm">
            <div className="rounded-xl bg-slate-50 dark:bg-slate-950 p-3 border border-slate-200/60 dark:border-slate-800">
              <div className="text-[11px] text-slate-400">Test AUROC</div>
              <div className="font-mono text-lg font-bold text-emerald-500 mt-0.5">
                {auroc > 0 ? auroc.toFixed(4) : '—'}
              </div>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-950 p-3 border border-slate-200/60 dark:border-slate-800">
              <div className="text-[11px] text-slate-400">Test AUPRC</div>
              <div className="font-mono text-lg font-bold text-cyan-500 mt-0.5">
                {auprc > 0 ? auprc.toFixed(4) : '—'}
              </div>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-950 p-3 border border-slate-200/60 dark:border-slate-800">
              <div className="text-[11px] text-slate-400">Utility Score</div>
              <div className="font-mono text-lg font-bold text-purple-400 mt-0.5">
                {utility > 0 ? utility.toFixed(4) : '—'}
              </div>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-950 p-3 border border-slate-200/60 dark:border-slate-800">
              <div className="text-[11px] text-slate-400">Ngưỡng tối ưu</div>
              <div className="font-mono text-lg font-bold text-amber-400 mt-0.5">
                {optThr.toFixed(2)}
              </div>
            </div>
          </div>

          <div className="rounded-xl bg-slate-50 dark:bg-slate-950 px-3.5 py-2.5 border border-slate-200/60 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="text-slate-400">Dữ liệu huấn luyện:</span>
            <span className="font-semibold text-slate-700 dark:text-slate-200">{datasetName}</span>
          </div>

          <div>
            <div className="flex justify-between text-xs text-slate-500 dark:text-slate-400 mb-1.5">
              <span>Chất lượng phân loại AUROC (Mục tiêu Production &gt; 0.75)</span>
              <span className="font-mono font-semibold">{(auroc * 100).toFixed(1)}%</span>
            </div>
            <div className="h-2.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-emerald-500 transition-all duration-500"
                style={{ width: `${Math.min(100, auroc * 100)}%` }}
              />
            </div>
          </div>
        </div>

        {/* MLOps Quick Links */}
        <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-4 shadow-sm">
          <h2 className="font-semibold text-base">Công cụ MLOps & Giám sát</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {mlopsLinks.map((item) => (
              <a
                key={item.name}
                href={item.url}
                target="_blank"
                rel="noreferrer"
                className="group rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3.5 hover:border-cyan-500/50 transition-colors flex items-start justify-between gap-2"
              >
                <div>
                  <div className="text-sm font-semibold group-hover:text-cyan-500 transition-colors">
                    {item.name}
                  </div>
                  <div className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">{item.desc}</div>
                </div>
                <ExternalLink className="w-4 h-4 text-slate-400 group-hover:text-cyan-500 shrink-0 mt-0.5" />
              </a>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
