import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import axios from 'axios'

import {
  ArrowLeft,
  Download,
  FileText,
  Image as ImageIcon,
  User,
  CheckCircle,
  AlertCircle,
} from 'lucide-react'

import { useAuth } from '../context/useAuth'

function Report() {
  const location = useLocation()
  const navigate = useNavigate()
  const { token } = useAuth()

  const patient = location.state

  const [imagePreviews, setImagePreviews] = useState(
    patient?.imagePreviews || []
  )

  const [loadingImages, setLoadingImages] = useState(false)

  // ==========================================================
  // REDIRECT IF NO REPORT DATA
  // ==========================================================

  useEffect(() => {
    if (!patient) {
      navigate('/dashboard', { replace: true })
    }
  }, [patient, navigate])

  // ==========================================================
  // LOAD IMAGES FOR HISTORY REPORT
  // ==========================================================

  useEffect(() => {
    if (!patient?.fromHistory) {
      return
    }

    if (!token) {
      return
    }

    const imageIds =
      patient.imageIds ||
      (patient.imageId ? [patient.imageId] : [])

    if (imageIds.length === 0) {
      return
    }

    let createdUrls = []

    const loadImages = async () => {
      try {
        setLoadingImages(true)

        const previews = []

        for (const imageId of imageIds) {
          try {
            const response = await axios.get(
              `/api/images/${imageId}`,
              {
                headers: {
                  Authorization: `Bearer ${token}`,
                },
                responseType: 'blob',
              }
            )

            const imageUrl = URL.createObjectURL(
              response.data
            )

            createdUrls.push(imageUrl)
            previews.push(imageUrl)
          } catch (imageError) {
            console.error(
              `Could not load image ${imageId}:`,
              imageError
            )
          }
        }

        setImagePreviews(previews)
      } finally {
        setLoadingImages(false)
      }
    }

    loadImages()

    return () => {
      createdUrls.forEach((url) => {
        URL.revokeObjectURL(url)
      })
    }
  }, [
    patient?.fromHistory,
    patient?.imageId,
    patient?.imageIds,
    token,
  ])

  // ==========================================================
  // IF NO DATA
  // ==========================================================

  if (!patient) {
    return null
  }

  // ==========================================================
  // PREDICTION
  // ==========================================================

  const prediction = patient.prediction || {}

  const disease =
    prediction.disease ||
    'Analysis completed'

  const diseaseLower =
    String(disease).toLowerCase()

  const isAlopecia =
    diseaseLower.includes('alopecia')

  const severity =
    isAlopecia
      ? prediction.severity || ''
      : ''

  const pattern =
    prediction.pattern || ''

  const scalpRegion =
    prediction.scalp_region || ''

  // ==========================================================
  // DATE
  // ==========================================================

  const formatDate = (value) => {
    if (!value) {
      return new Date().toLocaleDateString(
        'en-GB',
        {
          day: '2-digit',
          month: 'short',
          year: 'numeric',
        }
      )
    }

    const date = new Date(value)

    if (Number.isNaN(date.getTime())) {
      return String(value)
    }

    return date.toLocaleDateString(
      'en-GB',
      {
        day: '2-digit',
        month: 'short',
        year: 'numeric',
      }
    )
  }

  const reportDate =
    patient.created_at ||
    patient.date ||
    new Date()

  // ==========================================================
  // DOWNLOAD REPORT
  // ==========================================================

  const handleDownload = () => {
    window.print()
  }

  // ==========================================================
  // BACK
  // ==========================================================

  const handleBack = () => {
    if (patient.fromHistory) {
      navigate('/history')
    } else {
      navigate('/results', {
        state: patient,
      })
    }
  }

  // ==========================================================
  // PAGE
  // ==========================================================

  return (
    <div className="min-h-screen bg-slate-50 pt-24">

      {/* ======================================================
          HEADER
      ====================================================== */}

      <div className="border-b border-slate-200 bg-white">

        <div className="mx-auto max-w-6xl px-6 py-8">

          <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">

            <div>

              <p className="text-sm font-semibold text-teal-600">
                FUSION SCALP
              </p>

              <h1 className="mt-1 text-3xl font-bold text-slate-900">
                Scalp Analysis Report
              </h1>

              <p className="mt-1 text-slate-500">
                Detailed AI-assisted scalp analysis report.
              </p>

            </div>

            <button
              type="button"
              onClick={handleDownload}
              className="no-print flex w-fit items-center justify-center gap-2 rounded-xl bg-teal-500 px-6 py-3 font-semibold text-white shadow-md transition hover:bg-teal-600"
            >

              <Download size={18} />

              Download Report

            </button>

          </div>

        </div>

      </div>


      {/* ======================================================
          REPORT
      ====================================================== */}

      <main className="mx-auto max-w-5xl px-6 py-10">

        <div className="rounded-3xl border border-slate-200 bg-white shadow-sm">

          {/* ==================================================
              REPORT TITLE
              ================================================== */}

          <div className="border-b border-slate-200 px-6 py-8 sm:px-10">

            <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">

              <div className="flex items-center gap-4">

                <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-100">

                  <FileText
                    size={28}
                    className="text-teal-600"
                  />

                </div>

                <div>

                  <h2 className="text-2xl font-bold text-slate-900">
                    Patient Analysis Report
                  </h2>

                  <p className="mt-1 text-sm text-slate-500">
                    Generated by Fusion Scalp
                  </p>

                </div>

              </div>

              <div className="text-left sm:text-right">

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Report Date
                </p>

                <p className="mt-1 text-sm font-semibold text-slate-700">
                  {formatDate(reportDate)}
                </p>

              </div>

            </div>

          </div>


          {/* ==================================================
              PATIENT INFORMATION
              ================================================== */}

          <section className="border-b border-slate-200 px-6 py-8 sm:px-10">

            <div className="flex items-center gap-3">

              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-100">

                <User
                  size={22}
                  className="text-teal-600"
                />

              </div>

              <div>

                <h3 className="text-xl font-bold text-slate-900">
                  Patient Information
                </h3>

                <p className="text-sm text-slate-500">
                  Information provided during analysis.
                </p>

              </div>

            </div>


            <div className="mt-6 grid gap-6 sm:grid-cols-2">

              <div>

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Patient Name
                </p>

                <p className="mt-1 font-semibold text-slate-800">
                  {patient.patientName || '—'}
                </p>

              </div>


              <div>

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Age
                </p>

                <p className="mt-1 font-semibold text-slate-800">
                  {patient.age || '—'}
                </p>

              </div>


              <div>

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Gender
                </p>

                <p className="mt-1 font-semibold text-slate-800">
                  {patient.gender || '—'}
                </p>

              </div>


              <div>

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Previous Disease
                </p>

                <p className="mt-1 font-semibold text-slate-800">
                  {patient.previousDisease || 'No'}
                </p>

              </div>

            </div>


            {/* SYMPTOMS */}

            {patient.symptoms && (

              <div className="mt-6 rounded-2xl bg-slate-50 p-5">

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Reported Symptoms
                </p>

                <p className="mt-2 text-sm leading-6 text-slate-700">
                  {patient.symptoms}
                </p>

              </div>

            )}


            {/* PREVIOUS DISEASE DETAILS */}

            {patient.diseaseDetails && (

              <div className="mt-5 rounded-2xl bg-slate-50 p-5">

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Previous Disease Details
                </p>

                <p className="mt-2 text-sm leading-6 text-slate-700">
                  {patient.diseaseDetails}
                </p>

              </div>

            )}

          </section>


          {/* ==================================================
              UPLOADED IMAGES
              ================================================== */}

          <section className="border-b border-slate-200 px-6 py-8 sm:px-10">

            <div className="flex items-center gap-3">

              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-100">

                <ImageIcon
                  size={22}
                  className="text-blue-600"
                />

              </div>

              <div>

                <h3 className="text-xl font-bold text-slate-900">
                  Scalp Images
                </h3>

                <p className="text-sm text-slate-500">
                  Images used for the analysis.
                </p>

              </div>

            </div>


            {loadingImages ? (

              <div className="mt-6 rounded-2xl bg-slate-50 p-8 text-center">

                <p className="text-sm text-slate-500">
                  Loading scalp images...
                </p>

              </div>

            ) : imagePreviews.length > 0 ? (

              <div className="mt-6 grid gap-5 sm:grid-cols-2">

                {imagePreviews.map(
                  (image, index) => (

                    <div
                      key={`${image}-${index}`}
                      className="overflow-hidden rounded-2xl border border-slate-200"
                    >

                      <img
                        src={image}
                        alt={`Scalp image ${index + 1}`}
                        className="h-72 w-full object-cover"
                      />

                      <div className="border-t border-slate-200 bg-slate-50 px-4 py-3">

                        <p className="text-sm font-semibold text-slate-700">
                          Scalp Image {index + 1}
                        </p>

                      </div>

                    </div>

                  )
                )}

              </div>

            ) : (

              <div className="mt-6 rounded-2xl bg-slate-50 p-8 text-center">

                <ImageIcon
                  size={36}
                  className="mx-auto text-slate-300"
                />

                <p className="mt-2 text-sm text-slate-500">
                  Image preview is not available.
                </p>

              </div>

            )}

          </section>


          {/* ==================================================
              AI FINDINGS
              ================================================== */}

          <section className="border-b border-slate-200 px-6 py-8 sm:px-10">

            <div className="flex items-center gap-3">

              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-100">

                <CheckCircle
                  size={23}
                  className="text-teal-600"
                />

              </div>

              <div>

                <h3 className="text-xl font-bold text-slate-900">
                  AI Analysis Findings
                </h3>

                <p className="text-sm text-slate-500">
                  Results generated from the scalp analysis.
                </p>

              </div>

            </div>


            <div className="mt-6 grid gap-5 sm:grid-cols-2">


              {/* DISEASE */}

              <div className="rounded-2xl bg-slate-50 p-5">

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Detected Condition
                </p>

                <p className="mt-2 text-xl font-bold text-slate-900">
                  {disease}
                </p>

              </div>


               


               


               
            </div>

          </section>


          {/* ==================================================
              IMPORTANT NOTE
              ================================================== */}

          <section className="px-6 py-8 sm:px-10">

            <div className="flex gap-4 rounded-2xl border border-amber-200 bg-amber-50 p-5">

              <AlertCircle
                size={22}
                className="mt-0.5 shrink-0 text-amber-600"
              />

              <div>

                <h3 className="font-semibold text-amber-900">
                  Important Note
                </h3>

                <p className="mt-1 text-sm leading-6 text-amber-800">
                  This report is generated using AI-assisted
                  scalp image analysis and is intended for
                  informational purposes. It should not be
                  considered a medical diagnosis.
                </p>

              </div>

            </div>

          </section>

        </div>


        {/* ====================================================
            BOTTOM ACTIONS
            ==================================================== */}

        <div className="no-print mt-8 flex flex-col-reverse gap-4 sm:flex-row sm:justify-between">

          <button
            type="button"
            onClick={handleBack}
            className="flex items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-6 py-3 font-semibold text-slate-700 transition hover:bg-slate-50"
          >

            <ArrowLeft size={18} />

            {patient.fromHistory
              ? 'Back to History'
              : 'Back to Results'}

          </button>


          <button
            type="button"
            onClick={handleDownload}
            className="flex items-center justify-center gap-2 rounded-xl bg-teal-500 px-7 py-3 font-bold text-white shadow-md transition hover:bg-teal-600"
          >

            <Download size={18} />

            Download Report

          </button>

        </div>

      </main>


      {/* ======================================================
          PRINT STYLES
          ====================================================== */}

      <style>
        {`
          @media print {

            nav {
              display: none !important;
            }

            .no-print {
              display: none !important;
            }

            body {
              background: white !important;
            }

            main {
              max-width: 100% !important;
              padding: 0 !important;
            }

            .min-h-screen {
              min-height: auto !important;
            }

            .pt-24 {
              padding-top: 0 !important;
            }

            .shadow-sm,
            .shadow-md,
            .shadow-lg {
              box-shadow: none !important;
            }

            button {
              display: none !important;
            }
          }
        `}
      </style>

    </div>
  )
}

export default Report