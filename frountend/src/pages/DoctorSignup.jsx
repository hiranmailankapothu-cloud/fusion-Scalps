import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Stethoscope } from 'lucide-react'
import api from '../services/api'

export default function DoctorSignup() {
  const navigate = useNavigate()
  const [form, setForm] = useState({ name: '', email: '', password: '', medical_registration_number: '', qualification: '', specialization: '', hospital_or_clinic: '' })
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const change = (event) => setForm((current) => ({ ...current, [event.target.name]: event.target.value }))

  const submit = async (event) => {
    event.preventDefault()
    setError('')
    setLoading(true)
    try {
      await api.post('/api/auth/doctor-register', form)
      navigate('/login', { replace: true, state: { message: 'Registration submitted. You can sign in after an administrator verifies your account.' } })
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not submit doctor registration.')
    } finally { setLoading(false) }
  }

  const fields = [
    ['name', 'Full name', 'text'], ['email', 'Email address', 'email'], ['password', 'Password', 'password'],
    ['medical_registration_number', 'Medical registration number', 'text'], ['qualification', 'Qualification', 'text'],
    ['specialization', 'Specialization', 'text'], ['hospital_or_clinic', 'Hospital / Clinic (optional)', 'text'],
  ]
  return <main className="min-h-screen bg-slate-50 px-4 pb-16 pt-28">
    <form onSubmit={submit} className="mx-auto max-w-2xl rounded-3xl border border-slate-200 bg-white p-7 shadow-sm sm:p-10">
      <div className="mb-7 flex items-center gap-4"><div className="rounded-2xl bg-teal-50 p-4 text-teal-700"><Stethoscope size={30}/></div><div><h1 className="text-3xl font-bold text-slate-900">Doctor registration</h1><p className="mt-1 text-sm text-slate-500">Your account requires administrator verification.</p></div></div>
      {error && <p className="mb-5 rounded-xl bg-red-50 p-3 text-sm text-red-700">{error}</p>}
      <div className="grid gap-5 sm:grid-cols-2">{fields.map(([name, label, type]) => <label key={name} className="block"><span className="mb-2 block text-sm font-semibold text-slate-700">{label}</span><input name={name} type={type} value={form[name]} onChange={change} required={!['hospital_or_clinic'].includes(name)} minLength={name === 'password' ? 6 : undefined} className="w-full rounded-xl border border-slate-300 px-4 py-3 outline-none focus:border-teal-500 focus:ring-2 focus:ring-teal-100"/></label>)}</div>
      <div className="mt-6 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">Submitting this form does not immediately activate a doctor account. Access is enabled only after administrator approval.</div>
      <button disabled={loading} className="mt-6 w-full rounded-xl bg-teal-600 px-5 py-3 font-bold text-white hover:bg-teal-700 disabled:opacity-60">{loading ? 'Submitting…' : 'Submit registration'}</button>
      <p className="mt-5 text-center text-sm text-slate-600">Already registered? <Link to="/login" className="font-semibold text-teal-700">Sign in</Link></p>
    </form>
  </main>
}
