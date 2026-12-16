import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  HeartPulse,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Users,
} from 'lucide-react'
import { api } from '../api/client'
import { RiskBadge } from '../components/RiskBadge'
import { useAlerts } from '../context/AlertContext'
import type { PatientSummary, PatientsListResponse, RiskLevel } from '../types/icu'

type SortKey = 'priority' | 'risk_desc' | 'sofa_desc' | 'news2_desc'

function formatTime(iso: string | null) {
  if (!iso) return '--:--:--'
  return new Date(iso).toLocaleTimeString('vi-VN', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

export function PatientsPage() {
  const navigate = useNavigate()
  const { lastAlertEvent } = useAlerts()

  const [data, setData] = useState<PatientsListResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [query, setQuery] = useState('')
  const [levelFilter, setLevelFilter] = useState<'ALL' | RiskLevel>('ALL')
  const [roomFilter, setRoomFilter] = useState<string>('ALL')
  const [sortBy, setSortBy] = useState<SortKey>('priority')
  const [flashPatientId, setFlashPatientId] = useState<string | null>(null)

  const loadPatients = useCallback(async (isManual = false) => {
    if (isManual) setRefreshing(true)
    try {
      const res = await api.getPatients()
      setData(res)
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể tải danh sách bệnh nhân')
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    loadPatients()
    const timer = window.setInterval(() => loadPatients(false), 10000)
    return () => window.clearInterval(timer)
  }, [loadPatients])

  useEffect(() => {
    if (!lastAlertEvent) return
    const pid = lastAlertEvent.payload.patient_id
    setFlashPatientId(pid)
    loadPatients(false)
    const t = window.setTimeout(() => setFlashPatientId(null), 5000)
    return () => window.clearTimeout(t)
  }, [lastAlertEvent, loadPatients])

  const rooms = useMemo(() => {
    const set = new Set<string>()
    data?.patients.forEach((p) => set.add(p.room))
    return Array.from(set).sort()
  }, [data])

  const filteredPatients = useMemo(() => {
    if (!data) return []
    const q = query.trim().toLowerCase()
    const list = data.patients.filter((p) => {
      if (levelFilter !== 'ALL' && p.risk_level !== levelFilter) return false
      if (roomFilter !== 'ALL' && p.room !== roomFilter) return false
      if (q && !p.patient_id.toLowerCase().includes(q) && !p.name.toLowerCase().includes(q)) {
        return false
      }
      return true
    })

    const copy = [...list]
    if (sortBy === 'risk_desc') {
      copy.sort((a, b) => b.risk_score - a.risk_score)
    } else if (sortBy === 'sofa_desc') {
      copy.sort((a, b) => b.sofa_score - a.sofa_score || b.risk_score - a.risk_score)
    } else if (sortBy === 'news2_desc') {
      copy.sort((a, b) => b.news2_score - a.news2_score || b.risk_score - a.risk_score)
    } else {
      copy.sort((a, b) => Number(a.is_confirmed) - Number(b.is_confirmed) || b.risk_score - a.risk_score)
    }
    return copy
  }, [data, query, levelFilter, roomFilter, sortBy])

  const summary = data?.summary ?? { total: 0, critical: 0, warning: 0, stable: 0, pending_alerts: 0 }
  const pct = (n: number) => (summary.total > 0 ? Math.round((n / summary.total) * 100) : 0)

  const kpiCards: Array<{
    key: 'ALL' | RiskLevel
    label: string
    value: number
    sub: string
    barClass: string
    iconClass: string
    Icon: typeof Users
  }> = [
    {
      key: 'ALL',
      label: 'Tổng bệnh nhân ICU',
      value: summary.total,
      sub: `${rooms.length || 2} khu điều trị`,
      barClass: 'bg-cyan-500',
      iconClass: 'text-cyan-500 bg-cyan-500/10',
      Icon: Users,
    },
    {
      key: 'CRITICAL',
      label: 'Nguy cơ cao (Critical)',
      value: summary.critical,
      sub: `${pct(summary.critical)}% · Risk ≥ 70%`,
      barClass: 'bg-rose-500',
      iconClass: 'text-rose-500 bg-rose-500/10',
      Icon: ShieldAlert,
    },
    {
      key: 'WARNING',
      label: 'Cảnh báo (Warning)',
      value: summary.warning,
      sub: `${pct(summary.warning)}% · Theo dõi sát`,
      barClass: 'bg-amber-500',
      iconClass: 'text-amber-500 bg-amber-500/10',
      Icon: AlertTriangle,
    },
    {
      key: 'STABLE',
      label: 'Ổn định (Stable)',
      value: summary.stable,
      sub: `${pct(summary.stable)}% · Risk < 30%`,
      barClass: 'bg-emerald-500',
      iconClass: 'text-emerald-500 bg-emerald-500/10',
      Icon: ShieldCheck,
    },
  ]

  const renderVitalChip = (p: PatientSummary) => {
    const v = p.vitals
    const hrBad = v.heart_rate !== null && (v.heart_rate > 100 || v.heart_rate < 55)
    const spo2Bad = v.spo2 !== null && v.spo2 < 94
    const bpBad = v.systolic_bp !== null && v.systolic_bp < 95
    const tempBad = v.temperature !== null && (v.temperature >= 38.3 || v.temperature < 36.0)

    return (
      <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
        <span
          className={`px-2 py-0.5 rounded-md ${
            hrBad
              ? 'bg-rose-500/15 text-rose-600 dark:text-rose-400 font-semibold'
              : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
          }`}
        >
          HR {v.heart_rate !== null ? v.heart_rate.toFixed(0) : '-'}
        </span>
        <span
          className={`px-2 py-0.5 rounded-md ${
            spo2Bad
              ? 'bg-rose-500/15 text-rose-600 dark:text-rose-400 font-semibold'
              : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
          }`}
        >
          SpO₂ {v.spo2 !== null ? `${v.spo2.toFixed(0)}%` : '-'}
        </span>
        <span
          className={`px-2 py-0.5 rounded-md ${
            bpBad
              ? 'bg-rose-500/15 text-rose-600 dark:text-rose-400 font-semibold'
              : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
          }`}
        >
          BP {v.systolic_bp !== null ? v.systolic_bp.toFixed(0) : '-'}/
          {v.diastolic_bp !== null ? v.diastolic_bp.toFixed(0) : '-'}
        </span>
        <span
          className={`px-2 py-0.5 rounded-md hidden xl:inline-block ${
            tempBad
              ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400 font-semibold'
              : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
          }`}
        >
          {v.temperature !== null ? `${v.temperature.toFixed(1)}°C` : '-'}
        </span>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight flex items-center gap-2.5">
            <HeartPulse className="w-6 h-6 text-cyan-500" />
            <span>Màn hình theo dõi bệnh nhân ICU</span>
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">
            Dự đoán nguy cơ Sepsis trước 6 giờ (T+6h) · Cập nhật tự động mỗi 10 giây
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="text-xs text-slate-500 dark:text-slate-400 font-mono">
            Dữ liệu mới nhất: <span className="text-slate-800 dark:text-slate-200">{formatTime(data?.latest_timestamp ?? null)}</span>
          </div>
          <button
            type="button"
            onClick={() => loadPatients(true)}
            disabled={refreshing}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            <span>Làm mới</span>
          </button>
        </div>
      </div>

      {/* KPI Summary Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {kpiCards.map(({ key, label, value, sub, barClass, iconClass, Icon }) => {
          const active = levelFilter === key
          const width = key === 'ALL' ? 100 : pct(value)
          return (
            <button
              key={key}
              type="button"
              onClick={() => setLevelFilter(key)}
              className={`text-left rounded-2xl border p-4 sm:p-5 bg-white dark:bg-slate-900 transition-all hover:-translate-y-0.5 ${
                active
                  ? 'border-cyan-500 ring-2 ring-cyan-500/20 shadow-md'
                  : 'border-slate-200/80 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-500 dark:text-slate-400">{label}</span>
                <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${iconClass}`}>
                  <Icon className="w-4 h-4" />
                </div>
              </div>
              <div className="mt-3 flex items-baseline gap-2">
                <span className="text-3xl font-bold font-mono tabular-nums">{value}</span>
                <span className="text-xs text-slate-500 dark:text-slate-400 truncate">{sub}</span>
              </div>
              <div className="mt-3 h-1.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                <div className={`h-full rounded-full transition-all duration-500 ${barClass}`} style={{ width: `${width}%` }} />
              </div>
            </button>
          )
        })}
      </div>

      {/* Filter & Search Toolbar */}
      <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden shadow-sm">
        <div className="p-4 border-b border-slate-200/80 dark:border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-3">
          {/* Search */}
          <div className="relative flex-1 max-w-md">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm theo mã bệnh nhân (P001) hoặc họ tên..."
              className="w-full pl-9 pr-3 py-2 text-sm rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-cyan-500/40 focus:border-cyan-500"
            />
          </div>

          {/* Room & Sort filters */}
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={roomFilter}
              onChange={(e) => setRoomFilter(e.target.value)}
              className="px-3 py-2 text-xs font-medium rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-cyan-500/40"
            >
              <option value="ALL">Tất cả phòng ICU</option>
              {rooms.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>

            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortKey)}
              className="px-3 py-2 text-xs font-medium rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-cyan-500/40"
            >
              <option value="priority">Sắp xếp: Ưu tiên xử lý</option>
              <option value="risk_desc">Sắp xếp: Risk Score cao → thấp</option>
              <option value="sofa_desc">Sắp xếp: SOFA cao → thấp</option>
              <option value="news2_desc">Sắp xếp: NEWS2 cao → thấp</option>
            </select>

            <span className="text-xs text-slate-500 dark:text-slate-400 px-2">
              Hiển thị <strong className="text-slate-800 dark:text-slate-200">{filteredPatients.length}</strong> / {summary.total}
            </span>
          </div>
        </div>

        {error && (
          <div className="p-4 bg-rose-500/10 text-rose-600 dark:text-rose-400 text-sm border-b border-rose-500/20">
            Lỗi tải dữ liệu: {error}
          </div>
        )}

        {/* Patients Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                <th className="py-3 px-4 font-semibold">Bệnh nhân</th>
                <th className="py-3 px-4 font-semibold">Phòng</th>
                <th className="py-3 px-4 font-semibold">Sinh hiệu trực tiếp</th>
                <th className="py-3 px-4 font-semibold">SOFA / NEWS2</th>
                <th className="py-3 px-4 font-semibold min-w-[170px]">Nguy cơ T+6h</th>
                <th className="py-3 px-4 font-semibold">Trạng thái</th>
                <th className="py-3 px-4 text-right font-semibold"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 text-sm">
              {loading ? (
                <tr>
                  <td colSpan={7} className="py-12 text-center text-slate-400">
                    Đang tải dữ liệu bệnh nhân ICU...
                  </td>
                </tr>
              ) : filteredPatients.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-12 text-center text-slate-400">
                    Không có bệnh nhân phù hợp với bộ lọc hiện tại.
                  </td>
                </tr>
              ) : (
                filteredPatients.map((p) => {
                  const riskPct = Math.round(p.risk_score * 100)
                  const isFlashing = flashPatientId === p.patient_id
                  const leftBorder = p.is_confirmed
                    ? 'border-l-4 border-l-emerald-500/70'
                    : p.risk_level === 'CRITICAL'
                      ? 'border-l-4 border-l-rose-500'
                      : p.risk_level === 'WARNING'
                        ? 'border-l-4 border-l-amber-500'
                        : 'border-l-4 border-l-emerald-500/50'

                  return (
                    <tr
                      key={p.patient_id}
                      onClick={() => navigate(`/patients/${p.patient_id}`)}
                      className={`cursor-pointer transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/50 ${leftBorder} ${
                        isFlashing ? 'bg-rose-500/10' : p.is_confirmed ? 'opacity-75' : ''
                      }`}
                    >
                      <td className="py-3.5 px-4">
                        <div className="flex items-center gap-2.5">
                          <span className="font-mono text-xs font-bold px-2 py-1 rounded-lg bg-cyan-500/10 text-cyan-600 dark:text-cyan-400">
                            {p.patient_id}
                          </span>
                          <div>
                            <div className="font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                              <span>{p.name}</span>
                              {p.is_confirmed && (
                                <span className="inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">
                                  <CheckCircle2 className="w-3 h-3" />
                                  Đã xác nhận
                                </span>
                              )}
                            </div>
                            <div className="text-xs text-slate-500 dark:text-slate-400">
                              {p.gender === 'F' ? 'Nữ' : p.gender === 'M' ? 'Nam' : '—'}
                              {p.age ? ` · ${p.age} tuổi` : ''}
                            </div>
                          </div>
                        </div>
                      </td>

                      <td className="py-3.5 px-4">
                        <span className="inline-block px-2.5 py-1 rounded-lg text-xs font-medium bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300">
                          {p.room}
                        </span>
                      </td>

                      <td className="py-3.5 px-4">{renderVitalChip(p)}</td>

                      <td className="py-3.5 px-4 font-mono text-xs">
                        <div className="flex items-center gap-1.5">
                          <span className="px-2 py-0.5 rounded-md bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 font-semibold">
                            SOFA {p.sofa_score}
                          </span>
                          <span className="px-2 py-0.5 rounded-md bg-teal-500/10 text-teal-600 dark:text-teal-400 font-semibold">
                            NEWS2 {p.news2_score}
                          </span>
                        </div>
                      </td>

                      <td className="py-3.5 px-4">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-xs font-mono">
                            <span className="font-bold">{riskPct}%</span>
                            <span className="text-[11px] text-slate-400">
                              EW {Math.round(p.early_warning_probability * 100)}%
                            </span>
                          </div>
                          <div className="h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                            <div
                              className={`h-full rounded-full transition-all duration-500 ${
                                p.risk_level === 'CRITICAL'
                                  ? 'bg-gradient-to-r from-rose-500 to-pink-500'
                                  : p.risk_level === 'WARNING'
                                    ? 'bg-gradient-to-r from-amber-400 to-orange-500'
                                    : 'bg-gradient-to-r from-emerald-400 to-cyan-500'
                              }`}
                              style={{ width: `${Math.min(100, Math.max(2, riskPct))}%` }}
                            />
                          </div>
                        </div>
                      </td>

                      <td className="py-3.5 px-4">
                        <RiskBadge level={p.risk_level} />
                      </td>

                      <td className="py-3.5 px-4 text-right">
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-cyan-600 dark:text-cyan-400">
                          Chi tiết
                          <ChevronRight className="w-4 h-4" />
                        </span>
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
