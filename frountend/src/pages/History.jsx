import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Search,
  FileText,
  ChevronRight,
  Users,
  RefreshCw,
} from 'lucide-react'
import axios from 'axios'
import { useAuth } from '../context/useAuth'

async function fetchHistoryData(
  token,
  setPatients,
  setLoading,
  setError
) {
  if (!token) {
    setLoading(false)
    return
  }

  setLoading(true)
  setError('')

  try {
    const response = await axios.get('/api/history', {
      headers: {
        Authorization: `Bearer ${token}`,
      },
    })

    setPatients(response.data.history || [])
  } catch (error) {
    console.error('History error:', error)

    if (error.response?.data?.detail) {
      setError(error.response.data.detail)
    } else {
      setError('Could not connect to the backend.')
    }
  } finally {
    setLoading(false)
  }
}

function History() {
  const navigate = useNavigate()
  const { token } = useAuth()

  const [patients, setPatients] = useState([])
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')


  useEffect(() => {
    fetchHistoryData(
      token,
      setPatients,
      setLoading,
      setError
    )
  }, [token])

  const handleRefresh = () => {
    fetchHistoryData(
      token,
      setPatients,
      setLoading,
      setError
    )
  }

  const filteredPatients = useMemo(() => {
    const searchText = search.toLowerCase().trim()

    return [...patients]
      .filter((patient) => {
        const name = patient.patient_name || ''

        return name
          .toLowerCase()
          .includes(searchText)
      })
      .sort((a, b) => {
        const nameA = a.patient_name || ''
        const nameB = b.patient_name || ''

        return nameA.localeCompare(nameB)
      })
  }, [patients, search])

  const formatDate = (date) => {
    if (!date) {
      return '—'
    }

    const formattedDate = new Date(date)

    if (Number.isNaN(formattedDate.getTime())) {
      return '—'
    }

    return formattedDate.toLocaleDateString('en-IN', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
    })
  }

  const handleViewReport = (patient) => {
    navigate('/report', {
      state: {
        fromHistory: true,

        patientName: patient.patient_name || '',

        age: patient.age || '',

        gender: patient.gender || '',

        previousDisease:
          patient.previous_disease || '',

        symptoms:
          patient.symptoms || '',

        diseaseDetails:
          patient.disease_details || '',

        imageId:
          patient.image_id || '',

        imageIds:
          patient.image_ids || [patient.image_id],

        imagePreviews: [],

        created_at:
          patient.created_at || '',

        prediction: {
          image_id:
            patient.image_id || '',

          disease:
            patient.disease || '',

          pattern:
            patient.pattern || '',

          scalp_region:
            patient.scalp_region || '',
        },
      },
    })
  }

  return (
    <div className="min-h-screen bg-slate-50 pt-24">

      {/* Header */}

      <section className="bg-slate-950 px-6 py-16 text-white">

        <div className="mx-auto max-w-7xl">

          <div className="flex items-center justify-between">

            <div>

              <p className="mb-2 text-sm font-semibold uppercase tracking-[0.2em] text-teal-400">
                Patient Records
              </p>

              <h1 className="text-4xl font-bold md:text-5xl">
                Patient History
              </h1>

              <p className="mt-3 text-slate-300">
                View previous scalp analysis records and reports.
              </p>

            </div>

            <div className="hidden h-16 w-16 items-center justify-center rounded-2xl bg-teal-500/20 md:flex">

              <Users className="h-8 w-8 text-teal-400" />

            </div>

          </div>

        </div>

      </section>


      {/* Main Content */}

      <main className="mx-auto max-w-7xl px-6 py-10">

        {/* Search */}

        <div className="mb-8 flex flex-col gap-4 md:flex-row">

          <div className="relative flex-1">

            <Search className="absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 text-slate-400" />

            <input
              type="text"
              placeholder="Search patient by name..."
              value={search}
              onChange={(event) => {
                setSearch(event.target.value)
              }}
              className="w-full rounded-2xl border border-slate-200 bg-white py-4 pl-12 pr-5 text-slate-800 shadow-sm outline-none focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
            />

          </div>


          <button
            type="button"
            onClick={handleRefresh}
            disabled={loading}
            className="flex items-center justify-center gap-2 rounded-2xl bg-white px-6 py-4 font-semibold text-slate-700 shadow-sm transition hover:text-teal-600 disabled:opacity-50"
          >

            <RefreshCw
              className={`h-5 w-5 ${
                loading ? 'animate-spin' : ''
              }`}
            />

            Refresh

          </button>

        </div>


        {/* Error */}

        {error && (

          <div className="mb-6 rounded-2xl border border-red-200 bg-red-50 p-5 text-red-700">

            {error}

          </div>

        )}


        {/* Loading */}

        {loading && (

          <div className="rounded-3xl bg-white p-16 text-center shadow-sm">

            <RefreshCw className="mx-auto h-8 w-8 animate-spin text-teal-500" />

            <p className="mt-4 text-slate-500">
              Loading patient history...
            </p>

          </div>

        )}


        {/* Empty */}

        {!loading &&
          !error &&
          filteredPatients.length === 0 && (

            <div className="rounded-3xl bg-white p-16 text-center shadow-sm">

              <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-full bg-teal-50">

                <Users className="h-8 w-8 text-teal-500" />

              </div>

              <h2 className="mt-5 text-2xl font-bold text-slate-900">

                {search
                  ? 'No patients found'
                  : 'No patient history yet'}

              </h2>

              <p className="mt-2 text-slate-500">

                {search
                  ? 'Try another patient name.'
                  : 'Complete an analysis to create a patient record.'}

              </p>

            </div>

          )}


        {/* Patient Table */}

        {!loading &&
          filteredPatients.length > 0 && (

            <div className="overflow-hidden rounded-3xl bg-white shadow-sm">

              <div className="overflow-x-auto">

                <table className="w-full min-w-[850px]">

                  <thead>

                    <tr className="border-b border-slate-200 bg-slate-50">

                      <th className="px-6 py-5 text-left text-sm font-bold text-slate-600">
                        Patient
                      </th>

                      <th className="px-6 py-5 text-left text-sm font-bold text-slate-600">
                        Age
                      </th>

                      <th className="px-6 py-5 text-left text-sm font-bold text-slate-600">
                        Gender
                      </th>

                      <th className="px-6 py-5 text-left text-sm font-bold text-slate-600">
                        Condition
                      </th>

                      <th className="px-6 py-5 text-left text-sm font-bold text-slate-600">
                        Date
                      </th>

                      <th className="px-6 py-5 text-right text-sm font-bold text-slate-600">
                        Report
                      </th>

                    </tr>

                  </thead>


                  <tbody>

                    {filteredPatients.map((patient) => (

                      <tr
                        key={
                          patient.history_id ||
                          patient.image_id
                        }
                        className="border-b border-slate-100 hover:bg-slate-50"
                      >

                        {/* Patient */}

                        <td className="px-6 py-5">

                          <div className="flex items-center gap-4">

                            <div className="flex h-11 w-11 items-center justify-center rounded-full bg-teal-50 font-bold text-teal-600">

                              {(patient.patient_name || '?')
                                .charAt(0)
                                .toUpperCase()}

                            </div>

                            <div>

                              <p className="font-bold text-slate-900">

                                {patient.patient_name ||
                                  'Unknown'}

                              </p>

                              <p className="text-sm text-slate-500">
                                Patient record
                              </p>

                            </div>

                          </div>

                        </td>


                        {/* Age */}

                        <td className="px-6 py-5 text-slate-700">

                          {patient.age || '—'}

                        </td>


                        {/* Gender */}

                        <td className="px-6 py-5 text-slate-700">

                          {patient.gender || '—'}

                        </td>


                        {/* Condition */}

                        <td className="px-6 py-5">

                          <span className="rounded-full bg-teal-50 px-4 py-2 text-sm font-semibold text-teal-700">

                            {patient.disease ||
                              'Not available'}

                          </span>

                        </td>


                        {/* Date */}

                        <td className="px-6 py-5 text-slate-600">

                          {formatDate(
                            patient.created_at
                          )}

                        </td>


                        {/* Report */}

                        <td className="px-6 py-5 text-right">

                          <button
                            type="button"
                            onClick={() =>
                              handleViewReport(patient)
                            }
                            className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-4 py-3 text-sm font-bold text-white transition hover:bg-teal-600"
                          >

                            <FileText className="h-4 w-4" />

                            View Report

                            <ChevronRight className="h-4 w-4" />

                          </button>

                        </td>

                      </tr>

                    ))}

                  </tbody>

                </table>

              </div>

            </div>

          )}

      </main>

    </div>
  )
}

export default History