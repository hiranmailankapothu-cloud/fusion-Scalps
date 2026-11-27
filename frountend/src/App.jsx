import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import Navbar from './components/Navbar'
import ProtectedRoute from './components/ProtectedRoute'
import { useAuth } from './context/useAuth'
import Home from './pages/Home'
import Dashboard from './pages/Dashboard'
import Analysis from './pages/Analysis'
import Results from './pages/Results'
import Report from './pages/Report'
import HairCare from './pages/HairCare'
import History from './pages/History'
import Login from './pages/Login'
import Signup from './pages/Signup'
import DoctorSignup from './pages/DoctorSignup'
import NearbyHospitals from './pages/NearbyHospitals'
import PatientPrivacy from './pages/PatientPrivacy'
import DoctorDashboard from './pages/DoctorDashboard'
import AdminDashboard from './pages/AdminDashboard'

function DashboardRouter() {
  const { user } = useAuth()
  if (user?.role === 'admin') return <AdminDashboard />
  if (user?.role === 'doctor') return <DoctorDashboard />
  return <Dashboard />
}

function App() {
  return (
    <BrowserRouter>
      <Navbar />
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/hair-care" element={<HairCare />} />
        <Route path="/login" element={<Login />} />
        <Route path="/signup" element={<Signup />} />
        <Route path="/doctor-signup" element={<DoctorSignup />} />
        <Route path="/dashboard" element={<ProtectedRoute><DashboardRouter /></ProtectedRoute>} />
        <Route path="/analysis" element={<ProtectedRoute roles={['patient']}><Analysis /></ProtectedRoute>} />
        <Route path="/results" element={<ProtectedRoute roles={['patient']}><Results /></ProtectedRoute>} />
        <Route path="/report" element={<ProtectedRoute roles={['patient']}><Report /></ProtectedRoute>} />
        <Route path="/history" element={<ProtectedRoute roles={['patient']}><History /></ProtectedRoute>} />
        <Route path="/privacy" element={<ProtectedRoute roles={['patient']}><PatientPrivacy /></ProtectedRoute>} />
        <Route path="/nearby-hospitals" element={<ProtectedRoute><NearbyHospitals /></ProtectedRoute>} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}

export default App
