import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { ThemeProvider } from './context/ThemeContext'
import { AlertProvider } from './context/AlertContext'
import { Layout } from './components/Layout'
import { PatientsPage } from './pages/PatientsPage'
import { PatientDetailPage } from './pages/PatientDetailPage'
import { AlertsPage } from './pages/AlertsPage'
import { SystemPage } from './pages/SystemPage'

export default function App() {
  return (
    <ThemeProvider>
      <AlertProvider>
        <BrowserRouter>
          <Layout>
            <Routes>
              <Route path="/" element={<PatientsPage />} />
              <Route path="/patients/:patientId" element={<PatientDetailPage />} />
              <Route path="/alerts" element={<AlertsPage />} />
              <Route path="/system" element={<SystemPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Layout>
        </BrowserRouter>
      </AlertProvider>
    </ThemeProvider>
  )
}
