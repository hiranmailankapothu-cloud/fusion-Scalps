import { useEffect, useState } from 'react'
import { Activity, Users, UserCheck, Clock, RefreshCw, ShieldCheck } from 'lucide-react'
import api, { authConfig } from '../services/api'
import { useAuth } from '../context/useAuth'

const statCards = [
  ['total_users', 'Total users', Users], ['total_patients', 'Patients', Users],
  ['total_doctors', 'Doctors', UserCheck], ['pending_doctors', 'Pending doctors', Clock],
  ['total_images', 'Uploaded images', Activity], ['total_predictions', 'Predictions', Activity],
]

export default function AdminDashboard() {
  const { token, user } = useAuth()
  const [stats, setStats] = useState(null)
  const [pending, setPending] = useState([])
  const [activity, setActivity] = useState([])
  const [audit, setAudit] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [busyId, setBusyId] = useState('')
  const [notice, setNotice] = useState('')
  const [reasons, setReasons] = useState({})

  const load = async () => {
    setLoading(true); setError('')
    try {
      const config = authConfig(token)
      const [statsRes, pendingRes, activityRes, auditRes] = await Promise.all([
        api.get('/api/admin/dashboard/stats', config),
        api.get('/api/admin/doctors/pending', config),
        api.get('/api/admin/activity', config),
        api.get('/api/admin/audit-logs', config),
      ])
      setStats(statsRes.data)
      setPending(pendingRes.data.doctors || [])
      setActivity(activityRes.data.activities || [])
      setAudit(auditRes.data.audit_logs || [])
    } catch (err) { setError(err.response?.data?.detail || 'Could not load admin dashboard. Check that you are signed in as an active admin.') }
    finally { setLoading(false) }
  }

  useEffect(() => { if (token) load() }, [token])

  const verify = async (doctorId, decision) => {
    if (decision === 'rejected' && !reasons[doctorId]?.trim()) {
      setError('Enter a reason before rejecting a doctor registration.'); return
    }
    setBusyId(doctorId); setError(''); setNotice('')
    try {
      await api.patch(`/api/admin/doctors/${doctorId}/verify`, {
        decision,
        reason: reasons[doctorId] || '',
      }, authConfig(token))
      setNotice(`Doctor ${decision} successfully.`)
      await load()
    } catch (err) { setError(err.response?.data?.detail || `Could not ${decision} doctor.`) }
    finally { setBusyId('') }
  }

  return <main className="min-h-screen bg-slate-50 px-4 pb-16 pt-28"><div className="mx-auto max-w-7xl">
    <div className="mb-8 flex flex-wrap items-end justify-between gap-4"><div><p className="text-sm font-bold uppercase tracking-widest text-teal-700">Administration</p><h1 className="mt-2 text-3xl font-bold text-slate-900">Welcome, {user?.name || 'Admin'}</h1><p className="mt-2 text-slate-600">Manage doctor verification and monitor application activity.</p></div><button onClick={load} disabled={loading} className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-3 font-semibold"><RefreshCw size={17} className={loading ? 'animate-spin' : ''}/> Refresh</button></div>
    {error && <p className="mb-5 rounded-xl bg-red-50 p-4 text-sm text-red-700">{error}</p>}{notice && <p className="mb-5 rounded-xl bg-emerald-50 p-4 text-sm text-emerald-800">{notice}</p>}
    {loading && !stats ? <div className="rounded-2xl bg-white p-10 text-center text-slate-500">Loading administration data…</div> : <>
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">{statCards.map(([key, label, Icon]) => <div key={key} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"><div className="flex items-center justify-between"><span className="text-sm text-slate-500">{label}</span><Icon className="text-teal-700" size={20}/></div><p className="mt-3 text-3xl font-bold text-slate-900">{stats?.[key] ?? '—'}</p></div>)}</section>
      <section className="mt-7 rounded-3xl border border-slate-200 bg-white p-6"><div className="mb-5 flex items-center gap-2"><ShieldCheck className="text-teal-700"/><h2 className="text-xl font-bold">Doctor verification requests</h2><span className="rounded-full bg-amber-100 px-2.5 py-1 text-xs font-bold text-amber-800">{pending.length} pending</span></div>{pending.length ? <div className="space-y-4">{pending.map((doctor) => <article key={doctor.user_id} className="rounded-2xl border border-slate-200 p-5"><div className="grid gap-3 md:grid-cols-2"><div><h3 className="text-lg font-bold">{doctor.name}</h3><p className="text-sm text-slate-600">{doctor.email}</p><p className="mt-2 text-sm"><strong>Registration:</strong> {doctor.medical_registration_number}</p><p className="text-sm"><strong>Qualification:</strong> {doctor.qualification}</p></div><div><p className="text-sm"><strong>Specialization:</strong> {doctor.specialization}</p><p className="text-sm"><strong>Hospital / Clinic:</strong> {doctor.hospital_or_clinic || 'Not provided'}</p><p className="mt-2 break-all text-xs text-slate-500">ID: {doctor.user_id}</p></div></div><label className="mt-4 block"><span className="mb-1 block text-xs font-semibold text-slate-600">Reason (required for rejection)</span><input value={reasons[doctor.user_id] || ''} onChange={(e) => setReasons((prev) => ({ ...prev, [doctor.user_id]: e.target.value }))} className="w-full rounded-xl border border-slate-300 px-3 py-2" placeholder="Verification notes / rejection reason"/></label><div className="mt-4 flex flex-wrap gap-3"><button disabled={busyId === doctor.user_id} onClick={() => verify(doctor.user_id, 'approved')} className="rounded-xl bg-emerald-600 px-5 py-2.5 font-semibold text-white disabled:opacity-50">{busyId === doctor.user_id ? 'Processing…' : 'Approve'}</button><button disabled={busyId === doctor.user_id} onClick={() => verify(doctor.user_id, 'rejected')} className="rounded-xl border border-red-300 px-5 py-2.5 font-semibold text-red-700 disabled:opacity-50">Reject</button></div></article>)}</div> : <p className="text-sm text-slate-500">There are no pending doctor registrations.</p>}</section>
      <section className="mt-7 grid gap-6 lg:grid-cols-2"><div className="rounded-3xl border border-slate-200 bg-white p-6"><h2 className="mb-4 flex items-center gap-2 text-lg font-bold"><Activity size={19}/> Recent activity</h2>{activity.length ? <div className="space-y-3">{activity.slice(0, 12).map((item, i) => <div key={`${item.timestamp}-${i}`} className="border-b border-slate-100 pb-3"><p className="font-semibold text-slate-800">{String(item.action || 'Activity').replaceAll('_', ' ')}</p><p className="text-xs text-slate-500">{item.role} · {item.user_id}</p><p className="text-xs text-slate-500">{item.timestamp ? new Date(item.timestamp).toLocaleString() : ''}</p></div>)}</div> : <p className="text-sm text-slate-500">No activity has been logged yet.</p>}</div><div className="rounded-3xl border border-slate-200 bg-white p-6"><h2 className="mb-4 flex items-center gap-2 text-lg font-bold"><ShieldCheck size={19}/> Admin audit log</h2>{audit.length ? <div className="space-y-3">{audit.slice(0, 12).map((item, i) => <div key={`${item.timestamp}-${i}`} className="border-b border-slate-100 pb-3"><p className="font-semibold text-slate-800">{String(item.action || 'Admin action').replaceAll('_', ' ')}</p><p className="text-xs text-slate-500">Admin: {item.admin_id} · Doctor: {item.target_doctor_id}</p><p className="text-xs text-slate-500">{item.timestamp ? new Date(item.timestamp).toLocaleString() : ''}</p></div>)}</div> : <p className="text-sm text-slate-500">No administrative actions recorded yet.</p>}</div></section>
    </>}
  </div></main>
}
