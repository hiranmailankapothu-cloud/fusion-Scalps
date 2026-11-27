
import { useState } from 'react'
import axios from 'axios'
import { useAuth } from '../context/useAuth'

// Calculate straight-line distance using the Haversine formula
function calculateDistance(lat1, lon1, lat2, lon2) {
  const earthRadius = 6371

  const toRadians = (degrees) => degrees * (Math.PI / 180)

  const dLat = toRadians(lat2 - lat1)
  const dLon = toRadians(lon2 - lon1)

  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRadians(lat1)) *
    Math.cos(toRadians(lat2)) *
    Math.sin(dLon / 2) ** 2

  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a))

  return earthRadius * c
}

function NearbyHospitals() {
  const { token } = useAuth()

  const [location, setLocation] = useState(null)
  const [hospitals, setHospitals] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // Fetch nearby hospitals from FastAPI
  const fetchNearbyHospitals = async (latitude, longitude) => {
    try {
      const response = await axios.post(
        '/api/nearby-hospitals',
        {
          latitude,
          longitude,
          radius: 5000
        },
        {
          headers: {
            Authorization: `Bearer ${token}`
          }
        }
      )

      // Calculate straight-line distance for each hospital
      const hospitalResults = (response.data.hospitals || []).map(
        (hospital) => {
          let distance = null

          if (
            hospital.latitude != null &&
            hospital.longitude != null
          ) {
            distance = calculateDistance(
              latitude,
              longitude,
              hospital.latitude,
              hospital.longitude
            )
          }

          return {
            ...hospital,
            distance
          }
        }
      )

      // Sort hospitals from nearest to farthest
      hospitalResults.sort((a, b) => {
        if (a.distance === null) return 1
        if (b.distance === null) return -1

        return a.distance - b.distance
      })

      setHospitals(hospitalResults)

    } catch (err) {
      console.error('Hospital search error:', err)

      setError(
        err.response?.data?.detail ||
        'Unable to find nearby hospitals. Please try again.'
      )
    } finally {
      setLoading(false)
    }
  }

  // Get user's current GPS location
  const getCurrentLocation = () => {
    setError('')
    setLocation(null)
    setHospitals([])

    if (!token) {
      setError('Please log in again to search for nearby hospitals.')
      return
    }

    if (!navigator.geolocation) {
      setError('Geolocation is not supported by your browser.')
      return
    }

    setLoading(true)

    navigator.geolocation.getCurrentPosition(
      (position) => {
        const latitude = position.coords.latitude
        const longitude = position.coords.longitude

        setLocation({ latitude, longitude })

        // Send coordinates to FastAPI
        fetchNearbyHospitals(latitude, longitude)
      },
      (err) => {
        setLoading(false)

        if (err.code === 1) {
          setError(
            'Location permission denied. Please allow location access.'
          )
        } else if (err.code === 2) {
          setError('Your current location is unavailable.')
        } else {
          setError('Location request timed out. Please try again.')
        }
      },
      {
        enableHighAccuracy: true,
        timeout: 15000,
        maximumAge: 0
      }
    )
  }

  return (
    <div className="min-h-screen bg-slate-50 px-6 py-12 pt-36">
      <div className="mx-auto max-w-5xl">

        <h1 className="mb-3 text-3xl font-bold text-slate-900">
          Nearby Dermatology Hospitals
        </h1>

        <p className="mb-8 text-slate-600">
          Find dermatology hospitals and skin specialists near your current location.
        </p>

        {/* Location Search */}
        <div className="rounded-2xl bg-white p-8 shadow-md">

          <h2 className="mb-3 text-xl font-semibold">
            Find Hospitals Near You
          </h2>

          <p className="mb-6 text-slate-600">
            Share your current location to discover nearby dermatology hospitals.
          </p>

          <button
            onClick={getCurrentLocation}
            disabled={loading}
            className="rounded-lg bg-teal-600 px-6 py-3 font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
          >
            {loading
              ? 'Finding Nearby Hospitals...'
              : 'Get My Current Location'}
          </button>

          {error && (
            <p className="mt-4 rounded-lg bg-red-50 p-4 text-red-600">
              {error}
            </p>
          )}

        </div>

        {/* Hospital Results */}
        {hospitals.length > 0 && (
          <div className="mt-10">

            <h2 className="mb-2 text-2xl font-bold text-slate-900">
              Nearby Dermatology Hospitals ({hospitals.length})
            </h2>

            <p className="mb-5 text-sm text-slate-500">
              Hospitals are arranged by straight-line distance from your location.
              Actual road distance may be different.
            </p>

            <div className="grid gap-5 md:grid-cols-2">

              {hospitals.map((hospital) => (
                <div
                  key={hospital.place_id}
                  className="rounded-xl bg-white p-6 shadow-md"
                >

                  <h3 className="mb-2 text-lg font-bold text-slate-900">
                    {hospital.name}
                  </h3>

                  <p className="mb-3 text-sm text-slate-600">
                    {hospital.address}
                  </p>

                  {/* Straight-line Distance */}
                  {hospital.distance !== null && (
                    <p className="mb-3 text-sm font-semibold text-teal-700">
                      📍 {hospital.distance.toFixed(2)} km away
                    </p>
                  )}

                  {/* Rating and Reviews */}
                  {hospital.rating != null && (
                    <p className="mb-2 text-sm font-semibold text-amber-600">
                      ★ {hospital.rating}/5
                      {hospital.total_ratings != null &&
                        ` (${hospital.total_ratings} reviews)`}
                    </p>
                  )}

                  {/* Phone */}
                  {hospital.phone && (
                    <p className="mb-2 text-sm text-slate-700">
                      Phone: {hospital.phone}
                    </p>
                  )}

                  {/* Website and Maps */}
                  <div className="mt-4 flex flex-wrap gap-4">

                    {hospital.maps_url && (
                      <a
                        href={hospital.maps_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-semibold text-teal-700 hover:underline"
                      >
                        View on Google Maps
                      </a>
                    )}

                    {hospital.website && (
                      <a
                        href={hospital.website}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-semibold text-teal-700 hover:underline"
                      >
                        Visit Website
                      </a>
                    )}

                  </div>

                </div>
              ))}

            </div>
          </div>
        )}

        {/* No Results */}
        {!loading && location && hospitals.length === 0 && !error && (
          <p className="mt-8 text-slate-600">
            No dermatology hospitals were found. Try searching again.
          </p>
        )}

      </div>
    </div>
  )
}

export default NearbyHospitals
