import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { ThemeProvider } from './context/ThemeContext'
import { AlertProvider } from './context/AlertContext'
import { Layout } from './components/Layout'
import { PatientsPage } from './pages/PatientsPage'
import { PatientDetailPage } from './pages/PatientDetailPage'

function PlaceholderPage({ title }: { title: string }) {
  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center">
      <h1 className="text-xl font-bold">{title}</h1>
      <p className="text-sm text-slate-500 dark:text-slate-400 mt-2">Đang được xây dựng ở bước tiếp theo...</p>
    </div>
  )
}

export default function App() {
  return (
    <ThemeProvider>
      <AlertProvider>
        <BrowserRouter>
          <Layout>
            <Routes>
              <Route path="/" element={<PatientsPage />} />
              <Route path="/patients/:patientId" element={<PatientDetailPage />} />
              <Route path="/alerts" element={<PlaceholderPage title="Quản lý cảnh báo" />} />
              <Route path="/system" element={<PlaceholderPage title="Tổng quan hệ thống" />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Layout>
        </BrowserRouter>
      </AlertProvider>
    </ThemeProvider>
  )
}
