export type RiskLevel = 'CRITICAL' | 'WARNING' | 'STABLE'

export interface VitalsData {
  heart_rate: number | null
  systolic_bp: number | null
  diastolic_bp: number | null
  map?: number | null
  temperature: number | null
  spo2: number | null
  respiratory_rate: number | null
}

export interface LabsData {
  lactate: number | null
  wbc: number | null
  creatinine: number | null
  bilirubin: number | null
  platelet: number | null
  bun?: number | null
  glucose?: number | null
  potassium?: number | null
  hgb?: number | null
  hct?: number | null
}

export interface PatientSummary {
  patient_id: string
  name: string
  age: number | null
  gender: string
  room: string
  risk_score: number
  risk_level: RiskLevel
  sofa_score: number
  news2_score: number
  early_warning_probability: number
  early_warning_level: string
  vitals: VitalsData
  timestamp: string
  is_confirmed: boolean
  has_pending_alert: boolean
}

export interface PatientsListResponse {
  summary: {
    total: number
    critical: number
    warning: number
    stable: number
    pending_alerts: number
  }
  latest_timestamp: string | null
  patients: PatientSummary[]
}

export interface EarlyWarningData {
  early_warning_probability: number
  early_warning_level: string
  trend_score: number
  rate_of_change_score: number
  threshold_score: number
  contributing_factors: string[]
  time_window_minutes: number
}

export interface ShapFeature {
  feature: string
  shap_value: number
}

export interface PatientHistoryPoint {
  timestamp: string
  risk_score: number
  risk_level: RiskLevel
  sofa_score: number
  news2_score: number
  heart_rate: number | null
  systolic_bp: number | null
  diastolic_bp: number | null
  temperature: number | null
  spo2: number | null
  respiratory_rate: number | null
  lactate: number | null
}

export interface PendingAlertBrief {
  alert_id: string
  risk_level: string
  risk_score: number
  alert_type: string
  created_at: string
}

export interface PatientDetailResponse {
  patient: {
    patient_id: string
    name: string
    age: number | null
    gender: string
    room: string
  }
  latest: {
    risk_score: number
    risk_level: RiskLevel
    sofa_score: number
    news2_score: number
    inference_time_ms: number
    timestamp: string
  }
  vitals: VitalsData
  labs: LabsData
  early_warning: EarlyWarningData
  shap_features: ShapFeature[]
  pending_alert: PendingAlertBrief | null
  history: PatientHistoryPoint[]
}

export interface AlertItem {
  alert_id: string
  patient_id: string
  patient_name: string
  room: string
  risk_score: number
  risk_level: string
  alert_type: string
  sofa_score?: number
  news2_score?: number
  created_at: string
  acknowledged: boolean
  ack_by: string | null
  ack_at: string | null
}

export interface AlertStatsData {
  total_today: number
  critical_today: number
  warning_today: number
  avg_response_time_minutes: number
}

export interface AlertsListResponse {
  status: string
  pending_count: number
  stats: AlertStatsData
  alerts: AlertItem[]
}

export interface ModelBenchmarkEntry {
  label: string
  model_type: string
  run_id?: string
  feature_count: number
  test_auroc: number
  test_auprc: number
  test_utility: number
  test_f1?: number
  test_sensitivity?: number
  test_specificity?: number
  optimal_threshold: number
  ema_alpha?: number
  train_seconds?: number
  is_winner?: boolean
  weights?: Record<string, number>
  cross_hospital_auroc?: number
  cross_hospital_auprc?: number
  cross_hospital_utility?: number
}

export interface SystemHealthResponse {
  ml_service: {
    status: string
    model_version?: string
    model_type?: string
    winning_label?: string
    feature_count?: number
    model_auroc?: number
    model_auprc?: number
    model_utility?: number
    optimal_threshold?: number
    ema_alpha?: number
    dataset?: string
    ensemble_weights?: Record<string, number>
    model_benchmark?: Record<string, ModelBenchmarkEntry>
    cross_hospital?: Record<string, number>
    uptime_seconds?: number
  }
  alert_service: {
    status: string
  }
  alert_stats: AlertStatsData
  database: {
    status: string
    patients_count: number
    predictions_count: number
    alerts_count: number
    pending_alerts_count: number
    latest_prediction_at: string | null
  }
}

export interface WsCriticalAlertPayload {
  alert_id: string
  patient_id: string
  risk_score: number
  risk_level: string
  created_at: string
  sofa_score?: number
  news2_score?: number
}
