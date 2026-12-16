import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bell,
  CheckCircle2,
  Clock,
  RefreshCw,
  Search,
  ShieldAlert,
  Timer,
  UserCheck,
} from 'lucide-react'
import { api } from '../api/client'
import { RiskBadge } from '../components/RiskBadge'
import { useAlerts } from '../context/AlertContext'
import type { AlertItem, AlertsListResponse } from '../types/icu'

type AlertTab = 'all' | 'pending' | 'confirmed'

function formatDateTime(iso: string | null | undefined) {
  if (!iso) return '—'
  return new Date(iso).toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

export function AlertsPage() {
  const { lastAlertEvent, pushToast, refreshPendingCount } = useAlerts()

  const [tab, setTab] = useState<AlertTab>('all')
  const [data, setData] = useState<AlertsListResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [ackingId, setAckingId] = useState<string | null>(null)
  const [clinicianName, setClinicianName] = useState<string>(() => {
    return localStorage.getItem('icu-clinician') || 'Bác sĩ trực ICU'
  })

  const loadAlerts = useCallback(async () => {
    try {
      const res = await api.getAlerts(tab, 100)
      setData(res)
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể tải danh sách cảnh báo')
    } finally {
      setLoading(false)
    }
  }, [tab])

  useEffect(() => {
    setLoading(true)
    loadAlerts()
    const timer = window.setInterval(loadAlerts, 15000)
    return () => window.clearInterval(timer)
  }, [loadAlerts])

  useEffect(() => {
    if (lastAlertEvent) {
      loadAlerts()
    }
  }, [lastAlertEvent, loadAlerts])

  const handleClinicianChange = (val: string) => {
    setClinicianName(val)
    localStorage.setItem('icu-clinician', val)
  }

  const handleConfirm = async (alert: AlertItem) => {
    setAckingId(alert.alert_id)
    const ackBy = clinicianName.trim() || 'Bác sĩ trực ICU'
    try {
      await api.acknowledgeAlert(alert.alert_id, ackBy)
      pushToast({
        title: `Đã xác nhận cảnh báo ${alert.patient_id}`,
        body: `${alert.patient_name} · Xác nhận bởi ${ackBy}`,
        variant: 'success',
      })
      await Promise.all([loadAlerts(), refreshPendingCount()])
    } catch (err) {
      pushToast({
        title: 'Xác nhận cảnh báo thất bại',
        body: err instanceof Error ? err.message : 'Vui lòng thử lại',
        variant: 'critical',
      })
    } finally {
      setAckingId(null)
    }
  }

  const filteredAlerts = useMemo(() => {
    const list = data?.alerts ?? []
    const q = query.trim().toLowerCase()
    if (!q) return list
    return list.filter(
      (a) =>
        a.patient_id.toLowerCase().includes(q) ||
        a.patient_name.toLowerCase().includes(q) ||
        a.alert_id.toLowerCase().includes(q),
    )
  }, [data, query])

  const stats = data?.stats ?? {
    total_today: 0,
    critical_today: 0,
    warning_today: 0,
    avg_response_time_minutes: 0,
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight flex items-center gap-2.5">
            <Bell className="w-6 h-6 text-rose-500" />
            <span>Trung tâm Quản lý Cảnh báo</span>
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">
            Theo dõi và xác nhận cảnh báo Sepsis CRITICAL / Early Warning theo thời gian thực
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs">
            <UserCheck className="w-3.5 h-3.5 text-cyan-500 shrink-0" />
            <input
              type="text"
              value={clinicianName}
              onChange={(e) => handleClinicianChange(e.target.value)}
              placeholder="Tên người xác nhận"
              className="bg-transparent focus:outline-none w-36 font-medium"
            />
          </div>
          <button
            type="button"
            onClick={loadAlerts}
            className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            title="Làm mới"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Đang chờ xử lý</span>
            <ShieldAlert className="w-4 h-4 text-rose-500" />
          </div>
          <div className="mt-2 text-3xl font-bold font-mono text-rose-500 tabular-nums">
            {data?.pending_count ?? 0}
          </div>
          <div className="text-[11px] text-slate-400 mt-1">Chưa được bác sĩ xác nhận</div>
        </div>

        <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Cảnh báo hôm nay</span>
            <Bell className="w-4 h-4 text-cyan-500" />
          </div>
          <div className="mt-2 text-3xl font-bold font-mono tabular-nums">{stats.total_today}</div>
          <div className="text-[11px] text-slate-400 mt-1">Tổng lượt phát sinh trong ngày</div>
        </div>

        <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>CRITICAL hôm nay</span>
            <Clock className="w-4 h-4 text-amber-500" />
          </div>
          <div className="mt-2 text-3xl font-bold font-mono tabular-nums">{stats.critical_today}</div>
          <div className="text-[11px] text-slate-400 mt-1">Warning hôm nay: {stats.warning_today}</div>
        </div>

        <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Phản hồi trung bình</span>
            <Timer className="w-4 h-4 text-emerald-500" />
          </div>
          <div className="mt-2 text-3xl font-bold font-mono tabular-nums">
            {stats.avg_response_time_minutes.toFixed(1)}
            <span className="text-sm font-normal text-slate-400 ml-1">phút</span>
          </div>
          <div className="text-[11px] text-slate-400 mt-1">Thời gian xác nhận cảnh báo</div>
        </div>
      </div>

      {/* Table Card */}
      <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden shadow-sm">
        <div className="p-4 border-b border-slate-200/80 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          {/* Tabs */}
          <div className="inline-flex rounded-xl bg-slate-100 dark:bg-slate-800 p-1 text-xs font-medium self-start">
            {(
              [
                ['all', 'Tất cả'],
                ['pending', 'Chờ xử lý'],
                ['confirmed', 'Đã xác nhận'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`px-3.5 py-1.5 rounded-lg transition-colors ${
                  tab === key
                    ? 'bg-white dark:bg-slate-700 text-cyan-600 dark:text-cyan-400 shadow-sm'
                    : 'text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Search */}
          <div className="relative w-full sm:w-72">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm bệnh nhân hoặc mã alert..."
              className="w-full pl-9 pr-3 py-1.5 text-xs rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 focus:outline-none focus:ring-2 focus:ring-cyan-500/40"
            />
          </div>
        </div>

        {error && (
          <div className="p-4 bg-rose-500/10 text-rose-500 text-sm border-b border-rose-500/20">
            {error}
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                <th className="py-3 px-4 font-semibold">Mã Alert</th>
                <th className="py-3 px-4 font-semibold">Bệnh nhân</th>
                <th className="py-3 px-4 font-semibold">Mức độ & Risk</th>
                <th className="py-3 px-4 font-semibold">SOFA / NEWS2</th>
                <th className="py-3 px-4 font-semibold">Thời gian</th>
                <th className="py-3 px-4 font-semibold">Trạng thái</th>
                <th className="py-3 px-4 text-right font-semibold">Thao tác</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 text-sm">
              {loading ? (
                <tr>
                  <td colSpan={7} className="py-12 text-center text-slate-400">
                    Đang tải danh sách cảnh báo...
                  </td>
                </tr>
              ) : filteredAlerts.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-12 text-center text-slate-400">
                    Không có cảnh báo nào trong mục này.
                  </td>
                </tr>
              ) : (
                filteredAlerts.map((a) => (
                  <tr
                    key={a.alert_id}
                    className={`border-l-4 transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/40 ${
                      a.acknowledged ? 'border-l-emerald-500/70 opacity-75' : 'border-l-rose-500'
                    }`}
                  >
                    <td className="py-3.5 px-4 font-mono text-xs text-slate-400">
                      {a.alert_id.slice(0, 8)}…
                    </td>

                    <td className="py-3.5 px-4">
                      <Link
                        to={`/patients/${a.patient_id}`}
                        className="group inline-flex flex-col"
                      >
                        <span className="font-semibold text-cyan-600 dark:text-cyan-400 group-hover:underline">
                          {a.patient_id} · {a.patient_name}
                        </span>
                        <span className="text-xs text-slate-400">{a.room}</span>
                      </Link>
                    </td>

                    <td className="py-3.5 px-4">
                      <div className="flex items-center gap-2">
                        <RiskBadge level={a.risk_level} />
                        <span className="font-mono text-xs font-semibold">
                          {(a.risk_score * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5">
                        Loại: {a.alert_type === 'early_warning' ? 'Cảnh báo sớm' : 'Sepsis T+6h'}
                      </div>
                    </td>

                    <td className="py-3.5 px-4 font-mono text-xs">
                      SOFA {a.sofa_score ?? '-'} / NEWS2 {a.news2_score ?? '-'}
                    </td>

                    <td className="py-3.5 px-4 font-mono text-xs text-slate-500 dark:text-slate-400">
                      {formatDateTime(a.created_at)}
                    </td>

                    <td className="py-3.5 px-4">
                      {a.acknowledged ? (
                        <div>
                          <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-600 dark:text-emerald-400">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            Đã xác nhận
                          </span>
                          <div className="text-[11px] text-slate-400 mt-0.5">
                            {a.ack_by ?? '—'} · {formatDateTime(a.ack_at)}
                          </div>
                        </div>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-rose-500">
                          <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
                          Chờ xử lý
                        </span>
                      )}
                    </td>

                    <td className="py-3.5 px-4 text-right">
                      {!a.acknowledged && (
                        <button
                          type="button"
                          onClick={() => handleConfirm(a)}
                          disabled={ackingId === a.alert_id}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white transition-colors disabled:opacity-50"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          <span>{ackingId === a.alert_id ? 'Đang lưu...' : 'Xác nhận'}</span>
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
