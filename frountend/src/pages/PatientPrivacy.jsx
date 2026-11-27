import { useEffect, useState } from 'react'
import { ShieldCheck, History, FileText, RefreshCw } from 'lucide-react'
import api, { authConfig } from '../services/api'
import { useAuth } from '../context/useAuth'

const modes = [
  { value: 'private', title: 'Private', description: 'Only you can view your records.' },
  { value: 'all_verified', title: 'All verified doctors', description: 'Any doctor approved by the administrator can view your shared records.' },
  { value: 'selected', title: 'Selected doctors', description: 'Share records only with doctor accounts whose IDs you enter.' },
]

export default function PatientPrivacy() {
  const { token } = useAuth()
  const [mode, setMode] = useState('private')
  const [doctorIds, setDoctorIds] = useState('')
  const [logs, setLogs] = useState([])
  const [notes, setNotes] = useState([])
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const load = async () => {
    setLoading(true); setError('')
    try {
      const [consentRes, logsRes, notesRes] = await Promise.all([
        api.get('/api/patient/consent', authConfig(token)),
        api.get('/api/patient/access-history', authConfig(token)),
        api.get('/api/patient/doctor-notes', authConfig(token)),
      ])
      setMode(consentRes.data.access_mode || 'private')
      setDoctorIds((consentRes.data.selected_doctor_ids || []).join(', '))
      setLogs(logsRes.data.access_history || [])
      setNotes(notesRes.data.notes || [])
    } catch (err) { setError(err.response?.data?.detail || 'Could not load privacy settings.') }
    finally { setLoading(false) }
  }

  useEffect(() => { if (token) load() }, [token])

  const save = async (event) => {
    event.preventDefault(); setSaving(true); setMessage(''); setError('')
    const selected = doctorIds.split(',').map((v) => v.trim()).filter(Boolean)
    try {
      const response = await api.put('/api/patient/consent', {
        access_mode: mode,
        selected_doctor_ids: mode === 'selected' ? selected : [],
      }, authConfig(token))
      setMessage(response.data.message || 'Sharing preferences updated.')
      await load()
    } catch (err) { setError(err.response?.data?.detail || 'Could not update sharing preferences.') }
    finally { setSaving(false) }
  }

  return <main className="min-h-screen bg-slate-50 px-4 pb-16 pt-28"><div className="mx-auto max-w-5xl">
    <div className="mb-8"><p className="text-sm font-bold uppercase tracking-widest text-teal-700">Privacy & control</p><h1 className="mt-2 text-3xl font-bold text-slate-900">Your record sharing</h1><p className="mt-2 text-slate-600">Choose who can access your scalp analysis records. You can change or revoke access at any time.</p></div>
    {error && <p className="mb-5 rounded-xl bg-red-50 p-4 text-sm text-red-700">{error}</p>}{message && <p className="mb-5 rounded-xl bg-emerald-50 p-4 text-sm text-emerald-800">{message}</p>}
    <form onSubmit={save} className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
      <div className="mb-5 flex items-center gap-3"><ShieldCheck className="text-teal-700"/><h2 className="text-xl font-bold">Sharing permission</h2></div>
      <div className="space-y-3">{modes.map((item) => <label key={item.value} className={`flex cursor-pointer gap-3 rounded-2xl border p-4 ${mode === item.value ? 'border-teal-500 bg-teal-50' : 'border-slate-200'}`}><input type="radio" name="access_mode" value={item.value} checked={mode === item.value} onChange={() => setMode(item.value)} className="mt-1 accent-teal-600"/><span><strong className="block text-slate-900">{item.title}</strong><span className="mt-1 block text-sm text-slate-600">{item.description}</span></span></label>)}</div>
      {mode === 'selected' && <label className="mt-5 block"><span className="mb-2 block text-sm font-semibold text-slate-700">Verified doctor user IDs (comma-separated)</span><textarea value={doctorIds} onChange={(e) => setDoctorIds(e.target.value)} rows={3} placeholder="Paste doctor user IDs" className="w-full rounded-xl border border-slate-300 p-3 outline-none focus:border-teal-500"/><span className="mt-1 block text-xs text-slate-500">Use the doctor user ID, not their email address.</span></label>}
      <button disabled={saving || loading} className="mt-6 rounded-xl bg-teal-600 px-6 py-3 font-bold text-white hover:bg-teal-700 disabled:opacity-60">{saving ? 'Saving…' : 'Save sharing preferences'}</button>
    </form>
    <section className="mt-7 grid gap-6 lg:grid-cols-2">
      <div className="rounded-3xl border border-slate-200 bg-white p-6"><div className="mb-4 flex items-center justify-between"><h2 className="flex items-center gap-2 text-lg font-bold"><History size={19}/> Access history</h2><button onClick={load} className="text-slate-500 hover:text-teal-700" aria-label="Refresh"><RefreshCw size={17}/></button></div>{loading ? <p className="text-sm text-slate-500">Loading…</p> : logs.length ? <div className="space-y-3">{logs.map((log, i) => <div key={`${log.timestamp}-${i}`} className="border-b border-slate-100 pb-3 last:border-0"><p className="font-semibold text-slate-800">{String(log.action || 'Activity').replaceAll('_', ' ')}</p><p className="mt-1 text-xs text-slate-500">{log.actor_role || 'Patient'} · {log.actor_id || ''}</p><p className="text-xs text-slate-500">{log.timestamp ? new Date(log.timestamp).toLocaleString() : 'Date unavailable'}</p></div>)}</div> : <p className="text-sm text-slate-500">No access activity recorded yet.</p>}</div>
      <div className="rounded-3xl border border-slate-200 bg-white p-6"><h2 className="mb-4 flex items-center gap-2 text-lg font-bold"><FileText size={19}/> Doctor notes</h2>{loading ? <p className="text-sm text-slate-500">Loading…</p> : notes.length ? <div className="space-y-3">{notes.map((note) => <div key={note.note_id} className="rounded-xl bg-slate-50 p-4"><p className="text-sm leading-6 text-slate-700">{note.note}</p><p className="mt-2 text-xs text-slate-500">{note.doctor_name || 'Doctor'} · {note.created_at ? new Date(note.created_at).toLocaleString() : ''}</p></div>)}</div> : <p className="text-sm text-slate-500">No doctor notes available.</p>}</div>
    </section>
  </div></main>
}
