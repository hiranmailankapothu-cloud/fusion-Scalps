
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  FileText,
  Users,
  UserPlus,
  RefreshCw,
  ArrowRight,
  ClipboardList,
  ChevronRight,
} from 'lucide-react'
import axios from 'axios'
import { useAuth } from '../context/useAuth'

async function fetchDashboardData(
  token,
  setRecords,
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

    setRecords(response.data.history || [])
  } catch (error) {
    console.error('Dashboard error:', error)

    if (error.response?.data?.detail) {
      setError(error.response.data.detail)
    } else {
      setError('Could not connect to the backend.')
    }
  } finally {
    setLoading(false)
  }
}

function Dashboard() {
  const { token } = useAuth()

  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    fetchDashboardData(
      token,
      setRecords,
      setLoading,
      setError
    )
  }, [token])

  const handleRefresh = () => {
    fetchDashboardData(
      token,
      setRecords,
      setLoading,
      setError
    )
  }

  const uniquePatients = useMemo(() => {
    const patientKeys = new Set()

    records.forEach((record) => {
      const key = [
        record.patient_name || '',
        record.age || '',
        record.gender || '',
      ].join('|')

      patientKeys.add(key)
    })

    return patientKeys.size
  }, [records])

  const recentRecords = useMemo(() => {
    return [...records]
      .sort((a, b) => {
        const dateA = new Date(a.created_at || 0)
        const dateB = new Date(b.created_at || 0)

        return dateB - dateA
      })
      .slice(0, 5)
  }, [records])

  const formatDate = (dateString) => {
    if (!dateString) {
      return '—'
    }

    const date = new Date(dateString)

    if (Number.isNaN(date.getTime())) {
      return '—'
    }

    return date.toLocaleDateString('en-IN', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
    })
  }

  return (
    <div className="min-h-screen bg-slate-50 pt-20 sm:pt-24">

      {/* Dashboard Header */}

      <section className="bg-slate-950 px-4 py-8 text-white sm:px-6 sm:py-12 lg:py-14">

        <div className="mx-auto max-w-7xl">

          <div className="flex flex-col gap-6 md:flex-row md:items-center md:justify-between">

            <div>

              <p className="mb-2 text-xs font-semibold uppercase tracking-[0.2em] text-teal-400 sm:text-sm">
                Fusion Scalp
              </p>

              <h1 className="text-3xl font-bold sm:text-4xl md:text-5xl">
                Dashboard
              </h1>

              <p className="mt-3 max-w-xl text-sm leading-relaxed text-slate-300 sm:text-base">
                Your personal scalp analysis workspace and health history.
              </p>

            </div>

            {/* Header Buttons */}

            <div className="flex w-full flex-col gap-3 sm:w-auto sm:flex-row">

              <button
                type="button"
                onClick={handleRefresh}
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/20 px-5 py-3 font-semibold text-white transition hover:bg-white/10 disabled:opacity-50 sm:w-auto sm:py-4"
              >

                <RefreshCw
                  className={`h-5 w-5 ${
                    loading ? 'animate-spin' : ''
                  }`}
                />

                Refresh

              </button>

              <Link
                to="/analysis"
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-teal-500 px-6 py-3 font-bold text-white shadow-lg transition hover:bg-teal-400 sm:w-auto sm:py-4"
              >

                <UserPlus className="h-5 w-5" />

                New Analysis

              </Link>

            </div>

          </div>

        </div>

      </section>


      {/* Main Content */}

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 sm:py-10">

        {/* Error Message */}

        {error && (

          <div className="mb-6 flex flex-col gap-3 rounded-2xl border border-red-200 bg-red-50 px-4 py-4 text-red-700 sm:flex-row sm:items-center sm:justify-between sm:px-5">

            <p className="break-words text-sm sm:text-base">
              {error}
            </p>

            <button
              type="button"
              onClick={handleRefresh}
              className="self-start font-semibold underline sm:self-auto"
            >
              Retry
            </button>

          </div>

        )}


        {/* Loading */}

        {loading ? (

          <div className="flex min-h-[300px] items-center justify-center rounded-3xl bg-white shadow-sm sm:min-h-[400px]">

            <div className="text-center">

              <RefreshCw className="mx-auto h-9 w-9 animate-spin text-teal-500" />

              <p className="mt-4 text-sm text-slate-500 sm:text-base">
                Loading dashboard...
              </p>

            </div>

          </div>

        ) : (

          <>

            {/* Statistics Cards */}

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 sm:gap-6 lg:grid-cols-3">

              {/* Patients */}

              <div className="rounded-3xl bg-white p-5 shadow-sm transition hover:shadow-md sm:p-6">

                <div className="flex items-start justify-between">

                  <div>

                    <p className="text-sm font-semibold text-slate-500">
                      Profile entries
                    </p>

                    <p className="mt-2 text-3xl font-bold text-slate-900 sm:text-4xl">
                      {uniquePatients}
                    </p>

                  </div>

                  <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-teal-50 sm:h-12 sm:w-12">

                    <Users className="h-6 w-6 text-teal-600" />

                  </div>

                </div>

                <p className="mt-4 text-sm text-slate-500">
                  Distinct profile entries in your history
                </p>

              </div>


              {/* Analyses */}

              <div className="rounded-3xl bg-white p-5 shadow-sm transition hover:shadow-md sm:p-6">

                <div className="flex items-start justify-between">

                  <div>

                    <p className="text-sm font-semibold text-slate-500">
                      Analyses
                    </p>

                    <p className="mt-2 text-3xl font-bold text-slate-900 sm:text-4xl">
                      {records.length}
                    </p>

                  </div>

                  <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-blue-50 sm:h-12 sm:w-12">

                    <Activity className="h-6 w-6 text-blue-600" />

                  </div>

                </div>

                <p className="mt-4 text-sm text-slate-500">
                  Total scalp analyses
                </p>

              </div>


              {/* Reports */}

              <div className="rounded-3xl bg-white p-5 shadow-sm transition hover:shadow-md sm:p-6">

                <div className="flex items-start justify-between">

                  <div>

                    <p className="text-sm font-semibold text-slate-500">
                      Reports
                    </p>

                    <p className="mt-2 text-3xl font-bold text-slate-900 sm:text-4xl">
                      {records.length}
                    </p>

                  </div>

                  <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-purple-50 sm:h-12 sm:w-12">

                    <FileText className="h-6 w-6 text-purple-600" />

                  </div>

                </div>

                <p className="mt-4 text-sm text-slate-500">
                  Available reports
                </p>

              </div>

            </div>


            {/* Recent Analyses */}

            <div className="mt-8 overflow-hidden rounded-3xl bg-white shadow-sm sm:mt-10">

              <div className="flex flex-col gap-4 border-b border-slate-100 px-4 py-5 sm:flex-row sm:items-center sm:justify-between sm:px-6 sm:py-6">

                <div>

                  <h2 className="text-xl font-bold text-slate-900 sm:text-2xl">
                    Recent Analyses
                  </h2>

                  <p className="mt-1 text-sm text-slate-500">
                    Your latest scalp analysis records
                  </p>

                </div>

                <Link
                  to="/history"
                  className="inline-flex items-center gap-2 self-start font-semibold text-teal-600 hover:text-teal-700"
                >

                  View All

                  <ArrowRight className="h-4 w-4" />

                </Link>

              </div>


              {/* Empty State */}

              {recentRecords.length === 0 ? (

                <div className="px-4 py-12 text-center sm:px-6 sm:py-16">

                  <ClipboardList className="mx-auto h-12 w-12 text-slate-300" />

                  <h3 className="mt-4 text-lg font-bold text-slate-900 sm:text-xl">
                    No analyses yet
                  </h3>

                  <p className="mx-auto mt-2 max-w-sm text-sm text-slate-500 sm:text-base">
                    Start your first patient analysis to see records here.
                  </p>

                  <Link
                    to="/analysis"
                    className="mt-6 inline-flex items-center justify-center gap-2 rounded-xl bg-teal-500 px-5 py-3 font-bold text-white transition hover:bg-teal-400"
                  >

                    <UserPlus className="h-5 w-5" />

                    Start Analysis

                  </Link>

                </div>

              ) : (

                <div className="divide-y divide-slate-100">

                  {recentRecords.map((record) => (

                    <div
                      key={
                        record.history_id ||
                        record.image_id
                      }
                      className="flex flex-col gap-4 px-4 py-5 transition hover:bg-slate-50 sm:flex-row sm:items-center sm:justify-between sm:px-6"
                    >

                      {/* Patient Details */}

                      <div className="flex min-w-0 items-center gap-3 sm:gap-4">

                        <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-teal-50 font-bold text-teal-600 sm:h-12 sm:w-12">

                          {(record.patient_name || '?')
                            .charAt(0)
                            .toUpperCase()}

                        </div>

                        <div className="min-w-0">

                          <h3 className="break-words font-bold text-slate-900">
                            {record.patient_name || 'Unknown'}
                          </h3>

                          <p className="text-sm text-slate-500">
                            {record.age || '—'}
                            {' • '}
                            {record.gender || '—'}
                          </p>

                        </div>

                      </div>


                      {/* Disease, Date and View */}

                      <div className="flex flex-wrap items-center justify-between gap-3 sm:justify-end sm:gap-5">

                        <div className="min-w-0 text-left sm:text-right">

                          <span className="inline-flex max-w-full break-words rounded-full bg-teal-50 px-3 py-2 text-xs font-semibold text-teal-700 sm:px-4 sm:text-sm">

                            {record.disease ||
                              'Not available'}

                          </span>

                          <p className="mt-2 text-xs text-slate-400">
                            {formatDate(record.created_at)}
                          </p>

                        </div>


                        <Link
                          to="/report"
                          state={{
                            fromHistory: true,

                            patientName:
                              record.patient_name || '',

                            age:
                              record.age || '',

                            gender:
                              record.gender || '',

                            previousDisease:
                              record.previous_disease || '',

                            symptoms:
                              record.symptoms || '',

                            diseaseDetails:
                              record.disease_details || '',

                            imageId:
                              record.image_id || '',

                            imageIds:
                              record.image_ids || [
                                record.image_id,
                              ],

                            imagePreviews: [],

                            created_at:
                              record.created_at || '',

                            prediction: {
                              image_id:
                                record.image_id || '',

                              disease:
                                record.disease || '',

                              pattern:
                                record.pattern || '',

                              scalp_region:
                                record.scalp_region || '',
                            },
                          }}
                          className="inline-flex shrink-0 items-center gap-1 font-semibold text-slate-700 transition hover:text-teal-600"
                        >

                          View

                          <ChevronRight className="h-4 w-4" />

                        </Link>

                      </div>

                    </div>

                  ))}

                </div>

              )}

            </div>


            {/* Quick Actions */}

            <div className="mt-8 grid grid-cols-1 gap-4 sm:mt-10 sm:gap-6 md:grid-cols-2">

              {/* New Patient Analysis */}

              <Link
                to="/analysis"
                className="group rounded-3xl bg-slate-900 p-5 text-white transition hover:bg-slate-800 sm:p-8"
              >

                <div className="flex items-center justify-between">

                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-teal-500 sm:h-14 sm:w-14">

                    <UserPlus className="h-7 w-7" />

                  </div>

                  <ArrowRight className="h-6 w-6 transition group-hover:translate-x-1" />

                </div>

                <h3 className="mt-5 text-xl font-bold sm:mt-6 sm:text-2xl">
                  New Patient Analysis
                </h3>

                <p className="mt-2 text-sm leading-relaxed text-slate-300 sm:text-base">
                  Upload scalp images and enter patient information to begin a new analysis.
                </p>

              </Link>


              {/* Patient History */}

              <Link
                to="/history"
                className="group rounded-3xl border border-slate-200 bg-white p-5 transition hover:border-teal-300 hover:shadow-md sm:p-8"
              >

                <div className="flex items-center justify-between">

                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-teal-50 sm:h-14 sm:w-14">

                    <FileText className="h-7 w-7 text-teal-600" />

                  </div>

                  <ArrowRight className="h-6 w-6 text-slate-400 transition group-hover:translate-x-1 group-hover:text-teal-600" />

                </div>

                <h3 className="mt-5 text-xl font-bold text-slate-900 sm:mt-6 sm:text-2xl">
                  Patient History
                </h3>

                <p className="mt-2 text-sm leading-relaxed text-slate-500 sm:text-base">
                  Search previous patients and open their analysis reports.
                </p>

              </Link>

            </div>

          </>

        )}

      </main>

    </div>
  )
}

export default Dashboard
