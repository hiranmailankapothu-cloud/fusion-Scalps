
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import axios from 'axios'
import { useAuth } from '../context/useAuth'

import {
  ArrowRight,
  Upload,
  X,
  User,
  Calendar,
  VenusAndMars,
  Activity,
  FileText,
  Image as ImageIcon,
} from 'lucide-react'


function Analysis() {
  const navigate = useNavigate()
  const { user, token } = useAuth()

  const [patientName, setPatientName] = useState('')
  const [age, setAge] = useState('')
  const [gender, setGender] = useState('')
  const [previousDisease, setPreviousDisease] = useState('')
  const [symptoms, setSymptoms] = useState('')
  const [diseaseDetails, setDiseaseDetails] = useState('')
  const [images, setImages] = useState([])
  const [uploading, setUploading] = useState(false)

  const handleImageUpload = (event) => {
    const selectedFiles = Array.from(event.target.files)

    const validFiles = selectedFiles.filter((file) => {
      const validTypes = [
        'image/png',
        'image/jpeg',
        'image/jpg',
        'image/webp',
      ]

      if (!validTypes.includes(file.type)) {
        alert(`${file.name} is not a supported image type.`)
        return false
      }

      if (file.size > 5 * 1024 * 1024) {
        alert(`${file.name} is larger than 5 MB.`)
        return false
      }

      return true
    })

    setImages((previousImages) => [
      ...previousImages,
      ...validFiles,
    ])

    event.target.value = ''
  }

  const removeImage = (index) => {
    setImages((previousImages) =>
      previousImages.filter((_, i) => i !== index)
    )
  }

  const handleContinue = async () => {
    if (
      !patientName ||
      !age ||
      !gender ||
      !previousDisease ||
      !symptoms
    ) {
      alert('Please fill in all required patient details.')
      return
    }

    if (previousDisease === 'Yes' && !diseaseDetails) {
      alert('Please enter the previous disease details.')
      return
    }

    if (images.length === 0) {
      alert('Please upload at least one scalp image.')
      return
    }

    // Check authentication token
    if (!token) {
      alert('Please login again.')
      navigate('/login')
      return
    }

    setUploading(true)

    try {
      const uploadedImageIds = []

      for (const image of images) {
        const formData = new FormData()

        formData.append('file', image)

        const response = await axios.post(
          '/api/images/upload',
          formData,
          {
            headers: {
              Authorization: `Bearer ${token}`,
            },
          }
        )

        uploadedImageIds.push(response.data.image_id)
      }

      console.log(
        'All images uploaded:',
        uploadedImageIds
      )

      navigate('/results', {
        state: {
          patientName,
          age,
          gender,
          previousDisease,
          symptoms,
          diseaseDetails,

          imageIds: uploadedImageIds,
          imageId: uploadedImageIds[0],

          imagePreviews: images.map((image) =>
            URL.createObjectURL(image)
          ),
        },
      })
    } catch (error) {
      console.error('Image upload failed:', error)

      if (error.response?.status === 401) {
        alert('Your session has expired. Please login again.')
        navigate('/login')
      } else if (error.response?.data?.detail) {
        alert(error.response.data.detail)
      } else {
        alert('Image upload failed. Please try again.')
      }
    } finally {
      setUploading(false)
    }
  }

  return (
    <div className="min-h-screen bg-[#f4fbfb]">


      {/* Header */}
      <section className="px-6 pb-10 pt-32 text-center">

        <p className="text-sm font-bold tracking-[0.3em] text-teal-600">
          SCALP ANALYSIS
        </p>

        <h1 className="mt-3 text-4xl font-bold text-slate-900 md:text-5xl">
          Start Your Analysis
        </h1>

        <p className="mx-auto mt-4 max-w-2xl text-base leading-7 text-slate-600 md:text-lg">
          Enter the patient's details and upload scalp images
          for AI-assisted analysis.
        </p>

      </section>

      <main className="mx-auto w-full max-w-5xl px-5 pb-16">

        {/* Patient Details */}
        <section className="rounded-3xl bg-white p-6 shadow-[0_10px_40px_rgba(15,23,42,0.08)] md:p-8">

          <div className="mb-8 flex items-center gap-4">

            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-100">
              <User className="h-7 w-7 text-teal-600" />
            </div>

            <div>
              <h2 className="text-2xl font-bold text-slate-900">
                Patient Details
              </h2>

              <p className="mt-1 text-sm text-slate-500">
                Enter the basic information required for analysis.
              </p>
            </div>

          </div>

          <div className="grid gap-6 md:grid-cols-2">

            {/* Name */}
            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Patient Name
              </label>

              <div className="relative">

                <User className="absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 text-slate-400" />

                <input
                  type="text"
                  value={patientName}
                  onChange={(event) =>
                    setPatientName(event.target.value)
                  }
                  placeholder="Enter patient name"
                  className="w-full rounded-xl border border-slate-300 bg-white py-3 pl-12 pr-4 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
                />

              </div>

            </div>

            {/* Age */}
            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Age
              </label>

              <div className="relative">

                <Calendar className="absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 text-slate-400" />

                <input
                  type="number"
                  min="1"
                  max="120"
                  value={age}
                  onChange={(event) =>
                    setAge(event.target.value)
                  }
                  placeholder="Enter age"
                  className="w-full rounded-xl border border-slate-300 bg-white py-3 pl-12 pr-4 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
                />

              </div>

            </div>

            {/* Gender */}
            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Gender
              </label>

              <div className="relative">

                <VenusAndMars className="absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 text-slate-400" />

                <select
                  value={gender}
                  onChange={(event) =>
                    setGender(event.target.value)
                  }
                  className="w-full appearance-none rounded-xl border border-slate-300 bg-white py-3 pl-12 pr-4 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
                >

                  <option value="">
                    Select gender
                  </option>

                  <option value="Female">
                    Female
                  </option>

                  <option value="Male">
                    Male
                  </option>

                  <option value="Other">
                    Other
                  </option>

                </select>

              </div>

            </div>

            {/* Previous Disease */}
            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Previous Diseases
              </label>

              <div className="relative">

                <Activity className="absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 text-slate-400" />

                <select
                  value={previousDisease}
                  onChange={(event) =>
                    setPreviousDisease(event.target.value)
                  }
                  className="w-full appearance-none rounded-xl border border-slate-300 bg-white py-3 pl-12 pr-4 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
                >

                  <option value="">
                    Select an option
                  </option>

                  <option value="No">
                    No
                  </option>

                  <option value="Yes">
                    Yes
                  </option>

                </select>

              </div>

            </div>

          </div>

          {/* Previous Disease Details */}
          {previousDisease === 'Yes' && (
            <div className="mt-6">

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Previous Disease Details
              </label>

              <textarea
                value={diseaseDetails}
                onChange={(event) =>
                  setDiseaseDetails(event.target.value)
                }
                placeholder="Enter details about the previous disease"
                rows="4"
                className="w-full resize-none rounded-xl border border-slate-300 bg-white px-4 py-3 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
              />

            </div>
          )}

          {/* Symptoms */}
          <div className="mt-6">

            <label className="mb-2 block text-sm font-semibold text-slate-700">
              Symptoms
            </label>

            <textarea
              value={symptoms}
              onChange={(event) =>
                setSymptoms(event.target.value)
              }
              placeholder="Describe the patient's scalp or hair symptoms"
              rows="4"
              className="w-full resize-none rounded-xl border border-slate-300 bg-white px-4 py-3 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
            />

          </div>

        </section>

        {/* Image Upload */}
        <section className="mt-7 rounded-3xl bg-white p-6 shadow-[0_10px_40px_rgba(15,23,42,0.08)] md:p-8">

          <div className="mb-8 flex items-center gap-4">

            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-100">
              <ImageIcon className="h-7 w-7 text-teal-600" />
            </div>

            <div>
              <h2 className="text-2xl font-bold text-slate-900">
                Upload Scalp Images
              </h2>

              <p className="mt-1 text-sm text-slate-500">
                Upload one or more clear scalp images.
              </p>
            </div>

          </div>

          {/* Upload Box */}
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-teal-200 bg-teal-50/40 px-6 py-12 text-center transition hover:border-teal-400 hover:bg-teal-50">

            <div className="flex h-16 w-16 items-center justify-center rounded-full bg-teal-100">

              <Upload className="h-8 w-8 text-teal-600" />

            </div>

            <h3 className="mt-5 text-lg font-bold text-slate-800">
              Click to upload images
            </h3>

            <p className="mt-2 text-sm text-slate-500">
              PNG, JPG, JPEG or WebP
            </p>

            <p className="mt-1 text-xs text-slate-400">
              Maximum 5 MB per image
            </p>

            <input
              type="file"
              accept="image/png,image/jpeg,image/jpg,image/webp"
              multiple
              onChange={handleImageUpload}
              className="hidden"
            />

          </label>

          {/* Selected Images */}
          {images.length > 0 && (
            <div className="mt-8">

              <div className="mb-4 flex items-center justify-between">

                <h3 className="text-lg font-bold text-slate-900">
                  Selected Images
                </h3>

                <span className="rounded-full bg-teal-100 px-3 py-1 text-sm font-semibold text-teal-700">
                  {images.length} image{images.length !== 1 ? 's' : ''}
                </span>

              </div>

              <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">

                {images.map((image, index) => (

                  <div
                    key={`${image.name}-${index}`}
                    className="group relative overflow-hidden rounded-2xl border border-slate-200 bg-slate-50"
                  >

                    <img
                      src={URL.createObjectURL(image)}
                      alt={`Scalp image ${index + 1}`}
                      className="h-48 w-full object-cover"
                    />

                    <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/70 to-transparent p-4 pt-10">

                      <p className="truncate text-sm font-semibold text-white">
                        {image.name}
                      </p>

                    </div>

                    <button
                      type="button"
                      onClick={() => removeImage(index)}
                      className="absolute right-3 top-3 flex h-9 w-9 items-center justify-center rounded-full bg-white/90 text-slate-700 shadow-md transition hover:bg-red-500 hover:text-white"
                      aria-label={`Remove image ${index + 1}`}
                    >

                      <X className="h-5 w-5" />

                    </button>

                  </div>

                ))}

              </div>

            </div>
          )}

        </section>

        {/* Continue Button */}
        <div className="mt-10 flex justify-center">

          <button
            type="button"
            onClick={handleContinue}
            disabled={uploading}
            className="flex w-full max-w-md items-center justify-center gap-3 rounded-full bg-teal-500 px-8 py-4 text-lg font-bold text-white shadow-xl shadow-teal-500/20 transition hover:bg-teal-600 hover:shadow-teal-500/30 disabled:cursor-not-allowed disabled:opacity-60"
          >

            {uploading
              ? 'Uploading Images...'
              : 'Continue to Analysis'}

            {!uploading && (
              <ArrowRight className="h-6 w-6" />
            )}

          </button>

        </div>

        {/* Information */}
        <div className="mt-6 flex items-start gap-3 rounded-2xl border border-teal-100 bg-teal-50 p-5">

          <FileText className="mt-0.5 h-5 w-5 shrink-0 text-teal-600" />

          <p className="text-sm leading-6 text-slate-600">
            Please upload clear scalp images with good lighting.
            The images will be securely sent to the analysis
            backend for processing.
          </p>

        </div>

      </main>

    </div>
  )
}

export default Analysis
