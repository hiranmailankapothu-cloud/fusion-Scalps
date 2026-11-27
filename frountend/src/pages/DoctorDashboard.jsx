import { useEffect, useState } from 'react'
import { Users, RefreshCw, FileText, ClipboardList, Send, ShieldCheck } from 'lucide-react'
import api, { authConfig } from '../services/api'
import { useAuth } from '../context/useAuth'

export default function DoctorDashboard() {
  const { token, user } = useAuth()
  const [patients, setPatients] = useState([])
  const [selectedId, setSelectedId] = useState('')
  const [records, setRecords] = useState(null)
  const [notes, setNotes] = useState([])
  const [note, setNote] = useState('')
  const [loading, setLoading] = useState(true)
  const [detailLoading, setDetailLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const loadPatients = async () => {
    setLoading(true); setError('')
    try {
      const response = await api.get('/api/doctor/patients', authConfig(token))
      const list = response.data.patients || []
      setPatients(list)
      if (selectedId && !list.some((p) => p.user_id === selectedId)) {
        setSelectedId(''); setRecords(null); setNotes([])
      }
    } catch (err) { setError(err.response?.data?.detail || 'Could not load shared patients.') }
    finally { setLoading(false) }
  }

  useEffect(() => { if (token) loadPatients() }, [token])

  const openPatient = async (patientId) => {
    setSelectedId(patientId); setDetailLoading(true); setError(''); setNotice('')
    try {
      const [recordRes, noteRes] = await Promise.all([
        api.get(`/api/doctor/patients/${patientId}/records`, authConfig(token)),
        api.get(`/api/doctor/patients/${patientId}/notes`, authConfig(token)),
      ])
      setRecords(recordRes.data)
      setNotes(noteRes.data.notes || [])
    } catch (err) { setRecords(null); setNotes([]); setError(err.response?.data?.detail || 'Could not load patient records. Consent may have been revoked.') }
    finally { setDetailLoading(false) }
  }

  const addNote = async (event) => {
    event.preventDefault()
    if (!note.trim() || !selectedId) return
    try {
      await api.post(`/api/doctor/patients/${selectedId}/notes`, { note: note.trim() }, authConfig(token))
      setNote(''); setNotice('Note saved and made visible to the patient.')
      const response = await api.get(`/api/doctor/patients/${selectedId}/notes`, authConfig(token))
      setNotes(response.data.notes || [])
    } catch (err) { setError(err.response?.data?.detail || 'Could not save note.') }
  }

  return <main className="min-h-screen bg-slate-50 px-4 pb-16 pt-28"><div className="mx-auto max-w-7xl">
    <div className="mb-8 flex flex-wrap items-end justify-between gap-4"><div><p className="text-sm font-bold uppercase tracking-widest text-teal-700">Doctor workspace</p><h1 className="mt-2 text-3xl font-bold text-slate-900">Welcome, {user?.name || 'Doctor'}</h1><p className="mt-2 text-slate-600">Review only the patient records shared with your account.</p></div><button onClick={loadPatients} disabled={loading} className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-3 font-semibold text-slate-700"><RefreshCw size={17} className={loading ? 'animate-spin' : ''}/> Refresh</button></div>
    <div className="mb-6 grid gap-4 sm:grid-cols-3"><div className="rounded-2xl bg-white p-5 shadow-sm"><Users className="text-teal-700"/><p className="mt-3 text-sm text-slate-500">Patients sharing with you</p><p className="text-3xl font-bold">{patients.length}</p></div><div className="rounded-2xl bg-white p-5 shadow-sm"><ShieldCheck className="text-emerald-700"/><p className="mt-3 text-sm text-slate-500">Access model</p><p className="mt-1 font-bold">Patient consent required</p></div><div className="rounded-2xl bg-white p-5 shadow-sm"><FileText className="text-indigo-700"/><p className="mt-3 text-sm text-slate-500">Your selected patient</p><p className="mt-1 truncate font-bold">{records?.patient?.name || 'None selected'}</p></div></div>
    {error && <p className="mb-5 rounded-xl bg-red-50 p-4 text-sm text-red-700">{error}</p>}{notice && <p className="mb-5 rounded-xl bg-emerald-50 p-4 text-sm text-emerald-800">{notice}</p>}
    <div className="grid gap-6 lg:grid-cols-[320px_1fr]">
      <section className="rounded-3xl border border-slate-200 bg-white p-5"><h2 className="mb-4 text-lg font-bold">Shared patients</h2>{loading ? <p className="text-sm text-slate-500">Loading patients…</p> : patients.length ? <div className="space-y-2">{patients.map((patient) => <button key={patient.user_id} onClick={() => openPatient(patient.user_id)} className={`w-full rounded-xl border p-4 text-left transition ${selectedId === patient.user_id ? 'border-teal-500 bg-teal-50' : 'border-slate-200 hover:bg-slate-50'}`}><span className="block font-semibold text-slate-900">{patient.name}</span><span className="mt-1 block break-all text-xs text-slate-500">{patient.user_id}</span></button>)}</div> : <div className="py-8 text-center"><Users className="mx-auto text-slate-300" size={34}/><p className="mt-3 text-sm text-slate-500">No patients have shared records with you yet.</p></div>}</section>
      <section className="min-w-0 rounded-3xl border border-slate-200 bg-white p-5 sm:p-7"><h2 className="mb-5 flex items-center gap-2 text-lg font-bold"><ClipboardList size={20}/> Patient records</h2>{detailLoading ? <p className="text-sm text-slate-500">Loading records…</p> : records ? <>
        <div className="mb-5 rounded-2xl bg-slate-50 p-4"><h3 className="text-xl font-bold">{records.patient?.name}</h3><p className="mt-1 text-xs text-slate-500">Patient ID: {records.patient?.user_id}</p></div>
        <div className="grid gap-4 md:grid-cols-3"><div className="rounded-xl border p-4"><p className="text-sm text-slate-500">History records</p><p className="text-2xl font-bold">{records.history?.length || 0}</p></div><div className="rounded-xl border p-4"><p className="text-sm text-slate-500">Uploaded images</p><p className="text-2xl font-bold">{records.images?.length || 0}</p></div><div className="rounded-xl border p-4"><p className="text-sm text-slate-500">Predictions</p><p className="text-2xl font-bold">{records.predictions?.length || 0}</p></div></div>
        <h3 className="mt-7 mb-3 font-bold">Analysis history</h3>{records.history?.length ? <div className="space-y-3">{records.history.map((item, i) => <article key={item.history_id || `${item.image_id}-${i}`} className="rounded-xl border border-slate-200 p-4"><div className="flex flex-wrap justify-between gap-2"><strong>{item.disease || 'Analysis record'}</strong><span className="text-xs text-slate-500">{item.created_at ? new Date(item.created_at).toLocaleString() : 'Date unavailable'}</span></div><p className="mt-2 text-sm text-slate-600">Symptoms: {item.symptoms || 'Not provided'}</p><p className="mt-1 text-xs text-slate-500">Image ID: {item.image_id}</p></article>)}</div> : <p className="text-sm text-slate-500">No history records available.</p>}
        <h3 className="mt-7 mb-3 font-bold">Prediction results</h3>{records.predictions?.length ? <div className="space-y-3">{records.predictions.map((item, i) => <article key={`${item.image_id}-${i}`} className="rounded-xl bg-slate-50 p-4"><div className="flex flex-wrap justify-between gap-2"><strong>{item.disease || 'Prediction'}</strong><span className="text-sm text-slate-600">{item.confidence_percent ?? (item.confidence != null ? `${(item.confidence * 100).toFixed(1)}%` : '—')}</span></div><p className="mt-1 text-xs text-slate-500">{item.created_at ? new Date(item.created_at).toLocaleString() : ''}</p><p className="mt-2 whitespace-pre-line text-sm text-slate-600">{item.explanation || 'No explanation stored.'}</p></article>)}</div> : <p className="text-sm text-slate-500">No predictions available.</p>}
        <div className="mt-7 border-t pt-6"><h3 className="mb-3 font-bold">Your notes for this patient</h3>{notes.map((item) => <div key={item.note_id} className="mb-3 rounded-xl bg-indigo-50 p-4"><p className="whitespace-pre-wrap text-sm text-slate-700">{item.note}</p><p className="mt-2 text-xs text-slate-500">{item.created_at ? new Date(item.created_at).toLocaleString() : ''}</p></div>)}<form onSubmit={addNote} className="mt-4"><textarea value={note} onChange={(e) => setNote(e.target.value)} rows={3} maxLength={3000} placeholder="Add a clinical note (max 3000 characters)" className="w-full rounded-xl border border-slate-300 p-3 outline-none focus:border-teal-500"/><button disabled={!note.trim()} className="mt-3 inline-flex items-center gap-2 rounded-xl bg-teal-600 px-5 py-3 font-semibold text-white disabled:opacity-50"><Send size={16}/> Save note</button></form></div>
      </> : <div className="py-16 text-center"><ClipboardList className="mx-auto text-slate-300" size={40}/><p className="mt-3 text-slate-500">Select a patient to view shared records.</p></div>}</section>
    </div>
  </div></main>
}
