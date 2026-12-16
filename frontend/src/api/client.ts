import type {
  AlertsListResponse,
  PatientDetailResponse,
  PatientsListResponse,
  SystemHealthResponse,
} from '../types/icu'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  })
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}: ${resp.statusText}`)
  }
  return (await resp.json()) as T
}

export const api = {
  getPatients: () => fetchJson<PatientsListResponse>('/api/patients/'),
  getPatientDetail: (patientId: string) =>
    fetchJson<PatientDetailResponse>(`/api/patients/${encodeURIComponent(patientId)}/`),
  getAlerts: (status: 'all' | 'pending' | 'confirmed' = 'all', limit = 100) =>
    fetchJson<AlertsListResponse>(`/api/alerts/?status=${status}&limit=${limit}`),
  acknowledgeAlert: (alertId: string, ackBy = 'Bác sĩ trực ICU') =>
    fetchJson<{ ok: boolean; alert_id: string; ack_by: string; ack_at: string }>(
      `/api/alerts/${encodeURIComponent(alertId)}/acknowledge/`,
      {
        method: 'POST',
        body: JSON.stringify({ ack_by: ackBy }),
      },
    ),
  getAlertCount: () => fetchJson<{ pending: number }>('/api/alert-count/'),
  getSystemHealth: () => fetchJson<SystemHealthResponse>('/api/system/health/'),
}
