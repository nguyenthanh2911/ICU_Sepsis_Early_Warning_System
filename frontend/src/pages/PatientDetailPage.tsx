import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  Activity,
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  FlaskConical,
  HeartPulse,
  RefreshCw,
  TrendingUp,
} from 'lucide-react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api/client'
import { RiskBadge } from '../components/RiskBadge'
import { useAlerts } from '../context/AlertContext'
import type { PatientDetailResponse } from '../types/icu'

type MetricStatus = 'normal' | 'warn' | 'critical'

const FEATURE_LABELS: Record<string, string> = {
  heart_rate: 'Nhịp tim (HR)',
  systolic_bp: 'HA tâm thu (SBP)',
  diastolic_bp: 'HA tâm trương (DBP)',
  map: 'HA trung bình (MAP)',
  temperature: 'Nhiệt độ',
  spo2: 'SpO₂',
  respiratory_rate: 'Nhịp thở (RR)',
  lactate: 'Lactate',
  wbc: 'Bạch cầu (WBC)',
  creatinine: 'Creatinine',
  bilirubin: 'Bilirubin',
  platelet: 'Tiểu cầu (Platelet)',
  bun: 'Urê máu (BUN)',
  glucose: 'Đường huyết (Glucose)',
  potassium: 'Kali máu (K⁺)',
  hgb: 'Hemoglobin (Hgb)',
  hct: 'Hematocrit (Hct)',
  age: 'Tuổi',
  gender: 'Giới tính',
  hosp_adm_time: 'Thời gian nhập viện trước ICU',
  unit1: 'Khoa ICU Nội (MICU)',
  unit2: 'Khoa ICU Ngoại (SICU)',
  fio2: 'Nồng độ oxy thở vào (FiO₂)',
  ph: 'pH máu động mạch',
  paco2: 'PaCO₂',
  calcium: 'Canxi máu (Ca²⁺)',
  magnesium: 'Magiê máu (Mg²⁺)',
  phosphate: 'Phosphate máu',
  ast: 'Men gan (AST)',
  ptt: 'Đông máu (PTT)',
  shock_index: 'Chỉ số sốc (HR/SBP)',
  modified_shock_index: 'Chỉ số sốc cải tiến (HR/MAP)',
  pulse_pressure: 'Hiệu áp (SBP-DBP)',
  bun_creatinine_ratio: 'Tỷ lệ BUN/Creatinine',
  spo2_fio2_ratio: 'Tỷ lệ SpO₂/FiO₂',
  hr_temp_ratio: 'Tỷ lệ HR/Nhiệt độ',
  sofa_score: 'Điểm SOFA',
  news2_score: 'Điểm NEWS2',
  qsofa_score: 'Điểm qSOFA',
  sofa_delta_6h: 'ΔSOFA (6h)',
  sofa_delta_24h: 'ΔSOFA cấp tính (24h)',
  news2_delta_6h: 'ΔNEWS2 (6h)',
  creatinine_delta_24h: 'Δ Creatinine (24h)',
  wbc_delta_24h: 'Δ Bạch cầu (24h)',
  platelet_delta_24h: 'Δ Tiểu cầu (24h)',
  bun_delta_24h: 'Δ BUN (24h)',
  lactate_delta_12h: 'Δ Lactate (12h)',
  lactate_measured: 'Chỉ định đo Lactate',
  bilirubin_measured: 'Chỉ định đo Bilirubin',
  labs_measured_count: 'Số xét nghiệm đã đo',
  hours_since_last_lactate: 'Số giờ từ lần đo Lactate',
  hours_since_last_wbc: 'Số giờ từ lần đo WBC',
  hours_since_last_creatinine: 'Số giờ từ lần đo Creatinine',
  hours_since_last_platelet: 'Số giờ từ lần đo Tiểu cầu',
  hours_since_last_temperature: 'Số giờ từ lần đo Nhiệt độ',
  vital_obs_count_6h: 'Tần suất đo sinh tồn (6h)',
  lab_obs_count_24h: 'Tần suất chỉ định XN (24h)',
}

function formatFeatureLabel(raw: string): string {
  if (FEATURE_LABELS[raw]) return FEATURE_LABELS[raw]
  for (const [suffix, label] of [
    ['_mean_6h', 'TB 6h'],
    ['_std_6h', 'Biến thiên 6h'],
    ['_delta_6h', 'Δ 6h'],
    ['_mean_24h', 'TB 24h'],
    ['_min_24h', 'Thấp nhất 24h'],
    ['_max_24h', 'Cao nhất 24h'],
    ['_delta_24h', 'Δ 24h'],
    ['_dev_baseline', 'Lệch so với nền'],
  ] as const) {
    if (raw.endsWith(suffix)) {
      const base = raw.slice(0, -suffix.length)
      const shortBase =
        base === 'heart_rate' ? 'HR' :
        base === 'systolic_bp' ? 'SBP' :
        base === 'respiratory_rate' ? 'RR' :
        base === 'temperature' ? 'Nhiệt độ' :
        base === 'spo2' ? 'SpO₂' :
        base.toUpperCase()
      return `${shortBase} (${label})`
    }
  }
  return raw
}

function statusColors(status: MetricStatus) {
  if (status === 'critical') {
    return 'border-rose-500/40 bg-rose-500/5 text-rose-600 dark:text-rose-400'
  }
  if (status === 'warn') {
    return 'border-amber-500/40 bg-amber-500/5 text-amber-600 dark:text-amber-400'
  }
  return 'border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 text-emerald-600 dark:text-emerald-400'
}

export function PatientDetailPage() {
  const { patientId = '' } = useParams<{ patientId: string }>()
  const { lastAlertEvent, pushToast, refreshPendingCount } = useAlerts()

  const [data, setData] = useState<PatientDetailResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [acking, setAcking] = useState(false)
  const [chartTab, setChartTab] = useState<'risk' | 'vitals'>('risk')

  const loadDetail = useCallback(async () => {
    if (!patientId) return
    try {
      const res = await api.getPatientDetail(patientId)
      setData(res)
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể tải hồ sơ bệnh nhân')
    } finally {
      setLoading(false)
    }
  }, [patientId])

  useEffect(() => {
    setLoading(true)
    loadDetail()
    const timer = window.setInterval(loadDetail, 10000)
    return () => window.clearInterval(timer)
  }, [loadDetail])

  useEffect(() => {
    if (lastAlertEvent && lastAlertEvent.payload.patient_id === patientId) {
      loadDetail()
    }
  }, [lastAlertEvent, patientId, loadDetail])

  const handleAcknowledge = async () => {
    if (!data?.pending_alert) return
    setAcking(true)
    try {
      await api.acknowledgeAlert(data.pending_alert.alert_id)
      pushToast({
        title: `Đã xác nhận cảnh báo ${data.patient.patient_id}`,
        body: `Bệnh nhân ${data.patient.name} đã được đánh dấu đang xử lý.`,
        variant: 'success',
      })
      await Promise.all([loadDetail(), refreshPendingCount()])
    } catch (err) {
      pushToast({
        title: 'Xác nhận thất bại',
        body: err instanceof Error ? err.message : 'Vui lòng thử lại',
        variant: 'critical',
      })
    } finally {
      setAcking(false)
    }
  }

  const chartData = useMemo(() => {
    if (!data) return []
    return data.history.map((h) => ({
      time: new Date(h.timestamp).toLocaleTimeString('vi-VN', {
        hour: '2-digit',
        minute: '2-digit',
      }),
      risk: Number((h.risk_score * 100).toFixed(1)),
      hr: h.heart_rate !== null ? Number(h.heart_rate.toFixed(1)) : null,
      spo2: h.spo2 !== null ? Number(h.spo2.toFixed(1)) : null,
      sbp: h.systolic_bp !== null ? Number(h.systolic_bp.toFixed(1)) : null,
    }))
  }, [data])

  const shapChartData = useMemo(() => {
    if (!data) return []
    return data.shap_features.map((f) => ({
      name: formatFeatureLabel(f.feature),
      value: Number(f.shap_value.toFixed(4)),
    }))
  }, [data])

  if (loading) {
    return (
      <div className="py-16 text-center text-slate-400">
        Đang tải hồ sơ bệnh nhân {patientId}...
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className="rounded-2xl border border-rose-500/30 bg-rose-500/5 p-6 space-y-3">
        <div className="text-rose-500 font-semibold">{error ?? 'Không tìm thấy bệnh nhân'}</div>
        <Link to="/" className="inline-flex items-center gap-1.5 text-sm text-cyan-500 hover:underline">
          <ArrowLeft className="w-4 h-4" /> Quay lại danh sách bệnh nhân
        </Link>
      </div>
    )
  }

  const { patient, latest, vitals, labs, early_warning: ew, pending_alert: pendingAlert } = data

  const mapValue =
    vitals.map !== undefined && vitals.map !== null
      ? vitals.map
      : vitals.systolic_bp !== null && vitals.diastolic_bp !== null
        ? (vitals.systolic_bp + 2 * vitals.diastolic_bp) / 3
        : null

  const vitalCards: Array<{
    label: string
    value: string
    unit: string
    refRange: string
    status: MetricStatus
  }> = [
    {
      label: 'Nhịp tim (HR)',
      value: vitals.heart_rate !== null ? vitals.heart_rate.toFixed(1) : '-',
      unit: 'bpm',
      refRange: '60 – 100',
      status:
        vitals.heart_rate === null
          ? 'normal'
          : vitals.heart_rate >= 120 || vitals.heart_rate < 50
            ? 'critical'
            : vitals.heart_rate > 100 || vitals.heart_rate < 60
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Huyết áp (BP)',
      value:
        vitals.systolic_bp !== null
          ? `${vitals.systolic_bp.toFixed(0)}/${vitals.diastolic_bp?.toFixed(0) ?? '-'}`
          : '-',
      unit: 'mmHg',
      refRange: 'SBP > 100',
      status:
        vitals.systolic_bp === null
          ? 'normal'
          : vitals.systolic_bp <= 85
            ? 'critical'
            : vitals.systolic_bp <= 100
              ? 'warn'
              : 'normal',
    },
    {
      label: 'SpO₂',
      value: vitals.spo2 !== null ? vitals.spo2.toFixed(1) : '-',
      unit: '%',
      refRange: '95 – 100%',
      status:
        vitals.spo2 === null
          ? 'normal'
          : vitals.spo2 <= 92
            ? 'critical'
            : vitals.spo2 < 95
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Nhiệt độ',
      value: vitals.temperature !== null ? vitals.temperature.toFixed(1) : '-',
      unit: '°C',
      refRange: '36.3 – 37.8',
      status:
        vitals.temperature === null
          ? 'normal'
          : vitals.temperature >= 39.0 || vitals.temperature < 35.5
            ? 'critical'
            : vitals.temperature >= 38.3 || vitals.temperature < 36.0
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Nhịp thở (RR)',
      value: vitals.respiratory_rate !== null ? vitals.respiratory_rate.toFixed(1) : '-',
      unit: 'lần/phút',
      refRange: '12 – 20',
      status:
        vitals.respiratory_rate === null
          ? 'normal'
          : vitals.respiratory_rate >= 25
            ? 'critical'
            : vitals.respiratory_rate > 20
              ? 'warn'
              : 'normal',
    },
    {
      label: 'HA trung bình (MAP)',
      value: mapValue !== null ? mapValue.toFixed(0) : '-',
      unit: 'mmHg',
      refRange: '≥ 65 mmHg',
      status: mapValue === null ? 'normal' : mapValue < 65 ? 'critical' : mapValue < 70 ? 'warn' : 'normal',
    },
  ]

  const labCards: Array<{
    label: string
    value: string
    unit: string
    refRange: string
    status: MetricStatus
  }> = [
    {
      label: 'Lactate',
      value: labs.lactate !== null ? labs.lactate.toFixed(2) : '-',
      unit: 'mmol/L',
      refRange: '< 2.0',
      status:
        labs.lactate === null
          ? 'normal'
          : labs.lactate >= 4.0
            ? 'critical'
            : labs.lactate >= 2.0
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Bạch cầu (WBC)',
      value: labs.wbc !== null ? labs.wbc.toFixed(1) : '-',
      unit: 'K/μL',
      refRange: '4.0 – 12.0',
      status:
        labs.wbc === null
          ? 'normal'
          : labs.wbc >= 18 || labs.wbc < 3
            ? 'critical'
            : labs.wbc >= 12 || labs.wbc < 4
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Creatinine',
      value: labs.creatinine !== null ? labs.creatinine.toFixed(2) : '-',
      unit: 'mg/dL',
      refRange: '0.6 – 1.2',
      status:
        labs.creatinine === null
          ? 'normal'
          : labs.creatinine >= 2.0
            ? 'critical'
            : labs.creatinine > 1.2
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Bilirubin',
      value: labs.bilirubin !== null ? labs.bilirubin.toFixed(2) : '-',
      unit: 'mg/dL',
      refRange: '< 1.2',
      status:
        labs.bilirubin === null
          ? 'normal'
          : labs.bilirubin >= 2.0
            ? 'critical'
            : labs.bilirubin > 1.2
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Tiểu cầu (Platelet)',
      value: labs.platelet !== null ? labs.platelet.toFixed(0) : '-',
      unit: 'K/μL',
      refRange: '150 – 450',
      status:
        labs.platelet === null
          ? 'normal'
          : labs.platelet <= 100
            ? 'critical'
            : labs.platelet < 150
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Urê máu (BUN)',
      value: labs.bun != null ? labs.bun.toFixed(1) : '-',
      unit: 'mg/dL',
      refRange: '7 – 20',
      status:
        labs.bun == null
          ? 'normal'
          : labs.bun >= 40
            ? 'critical'
            : labs.bun > 20
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Đường huyết (Glucose)',
      value: labs.glucose != null ? labs.glucose.toFixed(0) : '-',
      unit: 'mg/dL',
      refRange: '70 – 140',
      status:
        labs.glucose == null
          ? 'normal'
          : labs.glucose >= 220 || labs.glucose < 60
            ? 'critical'
            : labs.glucose > 140 || labs.glucose < 70
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Kali máu (K⁺)',
      value: labs.potassium != null ? labs.potassium.toFixed(2) : '-',
      unit: 'mEq/L',
      refRange: '3.5 – 5.0',
      status:
        labs.potassium == null
          ? 'normal'
          : labs.potassium >= 5.5 || labs.potassium < 3.0
            ? 'critical'
            : labs.potassium > 5.0 || labs.potassium < 3.5
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Hemoglobin (Hgb)',
      value: labs.hgb != null ? labs.hgb.toFixed(1) : '-',
      unit: 'g/dL',
      refRange: '11.5 – 16.5',
      status:
        labs.hgb == null
          ? 'normal'
          : labs.hgb < 8.5
            ? 'critical'
            : labs.hgb < 11.0
              ? 'warn'
              : 'normal',
    },
    {
      label: 'Hematocrit (Hct)',
      value: labs.hct != null ? labs.hct.toFixed(1) : '-',
      unit: '%',
      refRange: '35 – 48',
      status:
        labs.hct == null
          ? 'normal'
          : labs.hct < 26
            ? 'critical'
            : labs.hct < 34
              ? 'warn'
              : 'normal',
    },
  ]

  const ewBars = [
    { label: 'Xác suất T+6h', val: ew.early_warning_probability, color: 'bg-gradient-to-r from-rose-500 to-purple-500' },
    { label: 'Xu hướng (Trend)', val: ew.trend_score, color: 'bg-gradient-to-r from-cyan-500 to-blue-500' },
    { label: 'Tốc độ biến đổi', val: ew.rate_of_change_score, color: 'bg-gradient-to-r from-amber-400 to-orange-500' },
    { label: 'Mức ngưỡng lâm sàng', val: ew.threshold_score, color: 'bg-gradient-to-r from-emerald-500 to-teal-500' },
  ]

  return (
    <div className="space-y-6">
      {/* Top Action Bar */}
      <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4 shadow-sm">
        <div className="flex items-center gap-3.5">
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Quay lại</span>
          </Link>
          <div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h1 className="text-lg sm:text-xl font-bold">{patient.name}</h1>
              <span className="font-mono text-xs font-bold px-2 py-0.5 rounded-md bg-cyan-500/10 text-cyan-600 dark:text-cyan-400">
                {patient.patient_id}
              </span>
              <RiskBadge level={latest.risk_level} />
            </div>
            <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              {patient.gender === 'F' ? 'Nữ' : patient.gender === 'M' ? 'Nam' : 'Không rõ'}
              {patient.age ? ` · ${patient.age} tuổi` : ''} · Phòng <strong className="text-slate-700 dark:text-slate-200">{patient.room}</strong>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <span className="px-3 py-1.5 rounded-xl font-mono text-xs font-semibold bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 ring-1 ring-indigo-500/20">
            SOFA: {latest.sofa_score}
          </span>
          <span className="px-3 py-1.5 rounded-xl font-mono text-xs font-semibold bg-teal-500/10 text-teal-600 dark:text-teal-400 ring-1 ring-teal-500/20">
            NEWS2: {latest.news2_score}
          </span>
          <button
            type="button"
            onClick={loadDetail}
            className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500"
            title="Cập nhật dữ liệu"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
          {pendingAlert && (
            <button
              type="button"
              onClick={handleAcknowledge}
              disabled={acking}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white shadow-sm transition-colors disabled:opacity-50"
            >
              <CheckCircle2 className="w-4 h-4" />
              <span>{acking ? 'Đang xác nhận...' : 'Xác nhận cảnh báo'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Main 12-Col Clinical Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column (4 cols): Risk Score + Early Warning */}
        <div className="lg:col-span-4 space-y-6">
          {/* Risk Score Card */}
          <div
            className={`rounded-2xl border p-6 bg-white dark:bg-slate-900 shadow-sm relative overflow-hidden ${
              latest.risk_level === 'CRITICAL'
                ? 'border-rose-500/50 animate-critical-pulse'
                : 'border-slate-200/80 dark:border-slate-800'
            }`}
          >
            <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span className="uppercase tracking-wider font-semibold">Nguy cơ Sepsis (T+6h)</span>
              <span className="font-mono">{latest.inference_time_ms.toFixed(1)} ms</span>
            </div>

            <div className="mt-5 flex items-baseline justify-between">
              <div
                className={`text-5xl sm:text-6xl font-bold font-mono tabular-nums ${
                  latest.risk_level === 'CRITICAL'
                    ? 'text-rose-500'
                    : latest.risk_level === 'WARNING'
                      ? 'text-amber-500'
                      : 'text-emerald-500'
                }`}
              >
                {(latest.risk_score * 100).toFixed(1)}
                <span className="text-2xl ml-0.5">%</span>
              </div>
              <div className="text-right">
                <div className="text-xs text-slate-400 font-mono">Score: {latest.risk_score.toFixed(3)}</div>
                <div className="mt-1.5">
                  <RiskBadge level={latest.risk_level} />
                </div>
              </div>
            </div>

            <div className="mt-5 h-2.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-700 ${
                  latest.risk_level === 'CRITICAL'
                    ? 'bg-gradient-to-r from-rose-500 to-pink-500'
                    : latest.risk_level === 'WARNING'
                      ? 'bg-gradient-to-r from-amber-400 to-orange-500'
                      : 'bg-gradient-to-r from-emerald-400 to-cyan-500'
                }`}
                style={{ width: `${Math.min(100, Math.max(3, latest.risk_score * 100))}%` }}
              />
            </div>

            <div className="mt-4 pt-4 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <Clock className="w-3.5 h-3.5 text-cyan-500" />
                Dự báo trước 6 giờ
              </span>
              <span className="font-mono">
                {new Date(latest.timestamp).toLocaleTimeString('vi-VN')}
              </span>
            </div>
          </div>

          {/* Early Warning Card */}
          <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-4 shadow-sm">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <TrendingUp className="w-4 h-4 text-cyan-500" />
                <span>Cảnh báo sớm (Early Warning)</span>
              </div>
              <span
                className={`text-[11px] font-bold px-2.5 py-0.5 rounded-full ${
                  ew.early_warning_level === 'HIGH'
                    ? 'bg-rose-500/15 text-rose-500'
                    : ew.early_warning_level === 'MEDIUM'
                      ? 'bg-amber-500/15 text-amber-500'
                      : 'bg-emerald-500/15 text-emerald-500'
                }`}
              >
                {ew.early_warning_level}
              </span>
            </div>

            <div className="space-y-3">
              {ewBars.map((b) => {
                const pctVal = Math.round(b.val * 100)
                return (
                  <div key={b.label} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-500 dark:text-slate-400">{b.label}</span>
                      <span className="font-mono font-semibold">{pctVal}%</span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                      <div className={`h-full rounded-full transition-all duration-500 ${b.color}`} style={{ width: `${pctVal}%` }} />
                    </div>
                  </div>
                )
              })}
            </div>

            {/* Contributing Factors */}
            <div className="pt-3 border-t border-slate-100 dark:border-slate-800">
              <div className="text-xs font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider mb-2">
                Yếu tố nguy cơ lâm sàng
              </div>
              {ew.contributing_factors.length > 0 ? (
                <ul className="space-y-1.5">
                  {ew.contributing_factors.map((factor) => (
                    <li
                      key={factor}
                      className="flex items-start gap-2 text-xs px-2.5 py-1.5 rounded-lg bg-amber-500/10 text-amber-700 dark:text-amber-300 border border-amber-500/20"
                    >
                      <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>{factor}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="text-xs text-emerald-600 dark:text-emerald-400 bg-emerald-500/10 px-3 py-2 rounded-lg">
                  Chưa ghi nhận yếu tố chuyển nặng bất thường.
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right Column (8 cols): Vitals, Labs, Charts */}
        <div className="lg:col-span-8 space-y-6">
          {/* 6 Vitals Grid */}
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-3">
              <HeartPulse className="w-4 h-4 text-rose-500" />
              <span>Chỉ số sinh tồn (Vitals)</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              {vitalCards.map((c) => (
                <div key={c.label} className={`rounded-xl border p-3.5 transition-colors ${statusColors(c.status)}`}>
                  <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{c.label}</div>
                  <div className="mt-1.5 flex items-baseline gap-1.5">
                    <span className="text-2xl font-bold font-mono tabular-nums">{c.value}</span>
                    <span className="text-[11px] text-slate-400">{c.unit}</span>
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">Ngưỡng: {c.refRange}</div>
                </div>
              ))}
            </div>
          </div>

          {/* 10 Lab Results Grid (PhysioNet 2019 core labs) */}
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-3">
              <FlaskConical className="w-4 h-4 text-purple-500" />
              <span>Chỉ số xét nghiệm (10 Lab PhysioNet 2019)</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              {labCards.map((c) => (
                <div key={c.label} className={`rounded-xl border p-3 transition-colors ${statusColors(c.status)}`}>
                  <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400 truncate">{c.label}</div>
                  <div className="mt-1 text-xl font-bold font-mono tabular-nums">{c.value}</div>
                  <div className="text-[10px] text-slate-400">
                    {c.unit} · {c.refRange}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Charts Grid */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            {/* Risk & Vitals Time-Series Chart */}
            <div className="xl:col-span-7 rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm">
              <div className="flex items-center justify-between gap-2 mb-4">
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <Activity className="w-4 h-4 text-cyan-500" />
                  <span>Diễn tiến 24 mốc gần nhất</span>
                </div>
                <div className="inline-flex rounded-lg bg-slate-100 dark:bg-slate-800 p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setChartTab('risk')}
                    className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                      chartTab === 'risk'
                        ? 'bg-white dark:bg-slate-700 text-cyan-600 dark:text-cyan-400 shadow-sm'
                        : 'text-slate-500'
                    }`}
                  >
                    Risk Score
                  </button>
                  <button
                    type="button"
                    onClick={() => setChartTab('vitals')}
                    className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                      chartTab === 'vitals'
                        ? 'bg-white dark:bg-slate-700 text-cyan-600 dark:text-cyan-400 shadow-sm'
                        : 'text-slate-500'
                    }`}
                  >
                    Sinh hiệu
                  </button>
                </div>
              </div>

              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  {chartTab === 'risk' ? (
                    <AreaChart data={chartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                      <defs>
                        <linearGradient id="riskFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.35} />
                          <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.02} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" />
                      <XAxis dataKey="time" tick={{ fontSize: 10 }} stroke="#94a3b8" />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} stroke="#94a3b8" unit="%" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          border: '1px solid #334155',
                          borderRadius: '10px',
                          fontSize: '12px',
                          color: '#f8fafc',
                        }}
                      />
                      <ReferenceLine y={70} stroke="#f43f5e" strokeDasharray="4 4" label={{ value: 'CRITICAL 70%', fill: '#f43f5e', fontSize: 10, position: 'insideTopRight' }} />
                      <ReferenceLine y={30} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: 'WARN 30%', fill: '#f59e0b', fontSize: 10, position: 'insideTopRight' }} />
                      <Area
                        type="monotone"
                        dataKey="risk"
                        name="Nguy cơ Sepsis (%)"
                        stroke="#06b6d4"
                        strokeWidth={2.5}
                        fill="url(#riskFill)"
                        isAnimationActive={false}
                      />
                    </AreaChart>
                  ) : (
                    <LineChart data={chartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" />
                      <XAxis dataKey="time" tick={{ fontSize: 10 }} stroke="#94a3b8" />
                      <YAxis tick={{ fontSize: 10 }} stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          border: '1px solid #334155',
                          borderRadius: '10px',
                          fontSize: '12px',
                          color: '#f8fafc',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Line type="monotone" dataKey="hr" name="HR (bpm)" stroke="#f43f5e" strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="spo2" name="SpO₂ (%)" stroke="#06b6d4" strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="sbp" name="SBP (mmHg)" stroke="#a855f7" strokeWidth={2} dot={false} isAnimationActive={false} />
                    </LineChart>
                  )}
                </ResponsiveContainer>
              </div>
            </div>

            {/* Top 5 SHAP Features Chart */}
            <div className="xl:col-span-5 rounded-2xl border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm flex flex-col">
              <div className="text-sm font-semibold mb-1">Giải thích AI — Top 5 SHAP</div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400 mb-4">
                <span className="text-rose-500 font-medium">■ Tăng nguy cơ</span> ·{' '}
                <span className="text-emerald-500 font-medium">■ Giảm nguy cơ</span>
              </div>

              {shapChartData.length > 0 ? (
                <div className="h-60 flex-1">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={shapChartData}
                      layout="vertical"
                      margin={{ top: 4, right: 16, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 10 }} stroke="#94a3b8" />
                      <YAxis type="category" dataKey="name" width={105} tick={{ fontSize: 11 }} stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          border: '1px solid #334155',
                          borderRadius: '10px',
                          fontSize: '12px',
                          color: '#f8fafc',
                        }}
                      />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Bar dataKey="value" name="SHAP value" radius={[4, 4, 4, 4]} isAnimationActive={false}>
                        {shapChartData.map((entry, idx) => (
                          <Cell key={idx} fill={entry.value >= 0 ? '#f43f5e' : '#10b981'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="flex-1 flex items-center justify-center text-xs text-slate-400 py-10 text-center">
                  Chưa có dữ liệu SHAP cho bệnh nhân này (sẽ tự cập nhật khi có bản ghi dự đoán mới từ ML Service).
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
