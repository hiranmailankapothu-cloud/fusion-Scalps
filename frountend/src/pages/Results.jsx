
import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import axios from 'axios'

import {
  ArrowLeft,
  ArrowRight,
  CheckCircle,
  FileText,
  Image as ImageIcon,
  Loader2,
  User,
  AlertCircle,
} from 'lucide-react'

import { useAuth } from '../context/useAuth'

function Results() {
  const location = useLocation()
  const navigate = useNavigate()

  const { token } = useAuth()

  const patient = location.state

  const isHistoryRecord = Boolean(patient?.fromHistory)
  const hasImage = Boolean(patient?.imageId)

  const [prediction, setPrediction] = useState(
    patient?.prediction || null
  )

  const [gradcamUrl, setGradcamUrl] = useState(null)

  const [loading, setLoading] = useState(
    Boolean(patient && !isHistoryRecord && hasImage)
  )

  const [error, setError] = useState(
    patient && !isHistoryRecord && !hasImage
      ? 'No uploaded image was found.'
      : ''
  )

  const [imagePreviews, setImagePreviews] = useState(
    patient?.imagePreviews || []
  )

  // ==========================================================
  // NO PATIENT DATA
  // ==========================================================

  useEffect(() => {
    if (!patient) {
      navigate('/dashboard', { replace: true })
    }
  }, [patient, navigate])

  // ==========================================================
  // LOAD IMAGES FOR HISTORY
  // ==========================================================

  useEffect(() => {
    if (!isHistoryRecord || !token) {
      return
    }

    const imageIds =
      patient?.imageIds ||
      (patient?.imageId ? [patient.imageId] : [])

    if (imageIds.length === 0) {
      return
    }

    let createdUrls = []
    let cancelled = false

    const loadImages = async () => {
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

      if (!cancelled) {
        setImagePreviews(previews)
      } else {
        createdUrls.forEach((url) =>
          URL.revokeObjectURL(url)
        )
      }
    }

    loadImages()

    return () => {
      cancelled = true

      createdUrls.forEach((url) => {
        URL.revokeObjectURL(url)
      })
    }
  }, [
    isHistoryRecord,
    patient?.imageId,
    patient?.imageIds,
    token,
  ])

  // ==========================================================
  // LOAD GRAD-CAM IMAGE
  // ==========================================================

  useEffect(() => {
    if (
      !prediction?.gradcam_filename ||
      !prediction?.image_id ||
      !token
    ) {
      return
    }

    let imageUrl = null
    let cancelled = false

    const loadGradcam = async () => {
      try {
        const response = await axios.get(
          `/api/gradcam/${prediction.image_id}`,
          {
            headers: {
              Authorization: `Bearer ${token}`,
            },
            responseType: 'blob',
          }
        )

        imageUrl = URL.createObjectURL(response.data)

        if (cancelled) {
          URL.revokeObjectURL(imageUrl)
        } else {
          setGradcamUrl(imageUrl)
        }

      } catch (error) {
        console.error('Could not load Grad-CAM:', error)
        setGradcamUrl(null)
      }
    }

    loadGradcam()

    return () => {
      cancelled = true

      if (imageUrl) {
        URL.revokeObjectURL(imageUrl)
      }
    }
  }, [
    prediction?.gradcam_filename,
    prediction?.image_id,
    token,
  ])

  // ==========================================================
  // RUN AI PREDICTION FOR NEW ANALYSIS
  // ==========================================================

  useEffect(() => {
    if (!patient || isHistoryRecord || !hasImage || !token) {
      return
    }

    let cancelled = false

    const runPrediction = async () => {
      try {
        setLoading(true)
        setError('')

        const response = await axios.post(
          `/api/predict/${patient.imageId}`,
          {},
          {
            headers: {
              Authorization: `Bearer ${token}`,
            },
          }
        )

        const result =
          response.data?.prediction ||
          response.data

        if (cancelled) {
          return
        }

        setPrediction(result)

        // ====================================================
        // SAVE RESULT TO MONGODB
        // ====================================================

        try {
          await axios.post(
            '/api/history',
            {
              patient_name: patient.patientName || '',

              age: String(patient.age || ''),

              gender: patient.gender || '',

              previous_disease:
                patient.previousDisease || '',

              symptoms: patient.symptoms || '',

              disease_details:
                patient.diseaseDetails || '',

              image_id: patient.imageId,

              image_ids:
                patient.imageIds || [patient.imageId],

              disease: result?.disease || '',
            },
            {
              headers: {
                Authorization: `Bearer ${token}`,
              },
            }
          )

        } catch (historyError) {
          console.error(
            'Could not save history:',
            historyError
          )
        }

      } catch (predictionError) {
        console.error(
          'Prediction error:',
          predictionError
        )

        if (!cancelled) {
          if (predictionError.response?.status === 401) {
            setError(
              'Your session has expired. Please login again.'
            )
          } else {
            setError(
              predictionError.response?.data?.detail ||
              'Unable to analyze the uploaded image.'
            )
          }
        }

      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    runPrediction()

    return () => {
      cancelled = true
    }

  }, [
    patient?.imageId,
    isHistoryRecord,
    hasImage,
    token,
  ])

  // ==========================================================
  // REPORT
  // ==========================================================

  const handleReport = () => {
    navigate('/report', {
      state: {
        ...patient,
        prediction,
        imagePreviews,
      },
    })
  }

  // ==========================================================
  // BACK
  // ==========================================================

  const handleBack = () => {
    if (isHistoryRecord) {
      navigate('/history')
    } else {
      navigate('/analysis')
    }
  }

  // ==========================================================
  // NO PATIENT
  // ==========================================================

  if (!patient) {
    return null
  }

  // ==========================================================
  // ERROR
  // ==========================================================

  if (error) {
    return (
      <div className="min-h-screen bg-slate-50 pt-28">

        <div className="mx-auto flex min-h-[70vh] max-w-5xl items-center justify-center px-6">

          <div className="w-full max-w-lg rounded-3xl border border-red-200 bg-white p-8 text-center shadow-sm">

            <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-red-100">

              <AlertCircle
                size={30}
                className="text-red-600"
              />

            </div>

            <h1 className="mt-5 text-2xl font-bold text-slate-900">
              Analysis Failed
            </h1>

            <p className="mt-3 text-slate-500">
              {error}
            </p>

            <button
              type="button"
              onClick={handleBack}
              className="mt-6 inline-flex items-center gap-2 rounded-xl bg-teal-500 px-6 py-3 font-semibold text-white transition hover:bg-teal-600"
            >
              <ArrowLeft size={18} />
              Go Back
            </button>

          </div>

        </div>

      </div>
    )
  }

  // ==========================================================
  // LOADING
  // ==========================================================

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-50 pt-28">

        <div className="mx-auto flex min-h-[70vh] max-w-5xl items-center justify-center px-6">

          <div className="text-center">

            <Loader2
              className="mx-auto h-12 w-12 animate-spin text-teal-500"
            />

            <h1 className="mt-5 text-2xl font-bold text-slate-900">
              Analyzing Scalp Image
            </h1>

            <p className="mt-2 text-slate-500">
              Please wait while the AI analyzes the uploaded image.
            </p>

          </div>

        </div>

      </div>
    )
  }

  // ==========================================================
  // RESULT DATA
  // ==========================================================

  const disease =
    prediction?.disease ||
    'Analysis completed'

  // ==========================================================
  // PAGE
  // ==========================================================

  return (
    <div className="min-h-screen bg-slate-50 pt-24">

      {/* HEADER */}

      <div className="border-b border-slate-200 bg-white">

        <div className="mx-auto max-w-6xl px-6 py-8">

          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">

            <div>

              <p className="text-sm font-semibold text-teal-600">
                FUSION SCALP
              </p>

              <h1 className="mt-1 text-3xl font-bold text-slate-900">
                Analysis Results
              </h1>

              <p className="mt-1 text-slate-500">
                {isHistoryRecord
                  ? 'Saved scalp analysis result.'
                  : 'AI-assisted scalp analysis result.'}
              </p>

            </div>

            {isHistoryRecord && (
              <div className="rounded-full bg-slate-100 px-4 py-2 text-sm font-semibold text-slate-600">
                Saved Result
              </div>
            )}

          </div>

        </div>

      </div>

      {/* MAIN */}

      <main className="mx-auto max-w-6xl px-6 py-10">

        {/* PATIENT DETAILS */}

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

          <div className="flex items-center gap-3">

            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-100">

              <User
                size={22}
                className="text-teal-600"
              />

            </div>

            <div>

              <h2 className="text-xl font-bold text-slate-900">
                Patient Details
              </h2>

              <p className="text-sm text-slate-500">
                Patient information from the analysis.
              </p>

            </div>

          </div>

          <div className="mt-6 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">

            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                Name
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

        </div>

        {/* IMAGES */}

        <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

          <div className="flex items-center gap-3">

            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-100">

              <ImageIcon
                size={22}
                className="text-blue-600"
              />

            </div>

            <div>

              <h2 className="text-xl font-bold text-slate-900">
                Uploaded Scalp Images
              </h2>

              <p className="text-sm text-slate-500">
                Images used for the scalp analysis.
              </p>

            </div>

          </div>

          {imagePreviews.length > 0 ? (

            <div className="mt-6 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">

              {imagePreviews.map((image, index) => (

                <div
                  key={`${image}-${index}`}
                  className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-50"
                >

                  <img
                    src={image}
                    alt={`Scalp image ${index + 1}`}
                    className="h-64 w-full object-cover"
                  />

                  <div className="border-t border-slate-200 bg-white px-4 py-3">

                    <p className="text-sm font-semibold text-slate-700">
                      Scalp Image {index + 1}
                    </p>

                  </div>

                </div>

              ))}

            </div>

          ) : (

            <div className="mt-6 rounded-xl bg-slate-50 p-6 text-center">

              <ImageIcon
                className="mx-auto text-slate-300"
                size={35}
              />

              <p className="mt-2 text-sm text-slate-500">
                Image preview is not available.
              </p>

            </div>

          )}

        </div>

        {/* GRAD-CAM */}

        {gradcamUrl && (
          <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

            <div className="flex items-center gap-3">

              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-purple-100">

                <ImageIcon
                  size={22}
                  className="text-purple-600"
                />

              </div>

              <div>

                <h2 className="text-xl font-bold text-slate-900">
                  Grad-CAM Visualization
                </h2>

                <p className="text-sm text-slate-500">
                  Regions that contributed to the model prediction.
                </p>

              </div>

            </div>

            <div className="mt-6 overflow-hidden rounded-2xl border border-slate-200 bg-slate-50">

              <img
                src={gradcamUrl}
                alt="Grad-CAM visualization"
                className="w-full object-contain"
              />

            </div>

          </div>
        )}

        {/* AI RESULT */}

        <div className="mt-6 rounded-2xl border border-teal-200 bg-white shadow-sm">

          <div className="border-b border-teal-100 bg-teal-50 px-6 py-5">

            <div className="flex items-center gap-3">

              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-100">

                <CheckCircle
                  size={24}
                  className="text-teal-600"
                />

              </div>

              <div>

                <h2 className="text-xl font-bold text-slate-900">
                  AI Analysis Result
                </h2>

                <p className="text-sm text-slate-500">
                  Detected scalp condition and relevant findings.
                </p>

              </div>

            </div>

          </div>

          <div className="p-6">

            <div className="grid gap-5 sm:grid-cols-2">

              {/* CONDITION */}

              <div className="rounded-2xl bg-slate-50 p-5">

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Detected Condition
                </p>

                <p className="mt-2 text-2xl font-bold text-slate-900">
                  {disease}
                </p>

              </div>

            </div>

            {/* AI-ASSISTED MEDICAL EXPLANATION */}

            {prediction?.explanation && (
              <div className="mt-5 rounded-2xl border border-blue-200 bg-blue-50 p-5">

                <div className="flex items-start gap-3">

                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-blue-100">

                    <FileText
                      size={20}
                      className="text-blue-600"
                    />

                  </div>

                  <div className="flex-1">

                    <h3 className="text-lg font-bold text-slate-900">
                      AI-Assisted Medical Explanation
                    </h3>

                    <p className="mt-1 text-xs text-slate-500">
                      Explanation generated using the application's
                      curated medical knowledge base.
                    </p>

                  </div>

                </div>

                <div className="mt-4 rounded-xl bg-white p-4">

                  <p className="whitespace-pre-line text-sm leading-7 text-slate-700">
                    {prediction.explanation}
                  </p>

                </div>

                <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50 p-4">

                  <p className="text-xs font-semibold uppercase tracking-wide text-amber-700">
                    Important
                  </p>

                  <p className="mt-1 text-sm leading-6 text-amber-800">
                    This AI-generated explanation is for general
                    informational purposes only. The AI prediction
                    is not a confirmed medical diagnosis. Please
                    consult a qualified healthcare professional for
                    proper evaluation and diagnosis.
                  </p>

                </div>

              </div>
            )}

            {/* SYMPTOMS */}

            {patient.symptoms && (
              <div className="mt-5 rounded-2xl border border-slate-200 p-5">

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Reported Symptoms
                </p>

                <p className="mt-2 text-sm leading-6 text-slate-700">
                  {patient.symptoms}
                </p>

              </div>
            )}

            {/* PREVIOUS DISEASE */}

            {patient.diseaseDetails && (
              <div className="mt-5 rounded-2xl border border-slate-200 p-5">

                <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Previous Disease Details
                </p>

                <p className="mt-2 text-sm leading-6 text-slate-700">
                  {patient.diseaseDetails}
                </p>

              </div>
            )}

          </div>

        </div>

        {/* ACTIONS */}

        <div className="mt-8 flex flex-col-reverse gap-4 sm:flex-row sm:justify-between">

          <button
            type="button"
            onClick={handleBack}
            className="flex items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-6 py-3 font-semibold text-slate-700 transition hover:bg-slate-50"
          >

            <ArrowLeft size={18} />

            {isHistoryRecord
              ? 'Back to History'
              : 'Back to Analysis'}

          </button>

          <button
            type="button"
            onClick={handleReport}
            className="flex items-center justify-center gap-2 rounded-xl bg-teal-500 px-7 py-3 font-bold text-white shadow-md transition hover:bg-teal-600"
          >

            <FileText size={19} />

            View Full Report

            <ArrowRight size={18} />

          </button>

        </div>

      </main>

    </div>
  )
}

export default Results
