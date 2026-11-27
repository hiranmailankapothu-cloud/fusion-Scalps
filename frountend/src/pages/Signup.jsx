import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import axios from 'axios'
import { UserPlus } from 'lucide-react'

function Signup() {
  const navigate = useNavigate()

  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')

  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (event) => {
    event.preventDefault()

    setError('')
    setSuccess('')

    if (password.length < 6) {
      setError('Password must contain at least 6 characters.')
      return
    }

    if (password !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }

    setLoading(true)

    try {
      // Create account
      await axios.post('/api/auth/register', {
        name: name.trim(),
        email: email.trim(),
        password,
      })

      setSuccess('Account created successfully. Please sign in to continue.')
      setTimeout(() => navigate('/login', { replace: true, state: { message: 'Your patient account was created. Please sign in.' } }), 900)

    } catch (error) {
      console.error('Signup error:', error)

      if (error.response?.data?.detail) {
        setError(error.response.data.detail)
      } else {
        setError(
          'Could not create your account. Please try again.'
        )
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 pt-24">

      <div className="mx-auto flex min-h-[calc(100vh-6rem)] max-w-6xl items-center justify-center px-6 py-12">

        <div className="w-full max-w-md rounded-3xl bg-white p-8 shadow-2xl">

          {/* Icon */}

          <div className="mb-6 flex justify-center">

            <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-teal-50">

              <UserPlus className="h-8 w-8 text-teal-500" />

            </div>

          </div>


          {/* Heading */}

          <div className="mb-8 text-center">

            <h1 className="text-3xl font-bold text-slate-900">
              Create Account
            </h1>

            <p className="mt-2 text-slate-500">
              Create your Fusion Scalp account
            </p>

          </div>


          {/* Error */}

          {error && (

            <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-600">

              {error}

            </div>

          )}


          {/* Success */}

          {success && (

            <div className="mb-5 rounded-xl border border-green-200 bg-green-50 px-4 py-3 text-sm text-green-600">

              {success}

            </div>

          )}


          {/* Form */}

          <form
            onSubmit={handleSubmit}
            className="space-y-5"
          >

            {/* Name */}

            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Full Name
              </label>

              <input
                type="text"
                value={name}
                onChange={(event) =>
                  setName(event.target.value)
                }
                placeholder="Enter your name"
                required
                className="w-full rounded-xl border border-slate-300 px-4 py-3 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
              />

            </div>


            {/* Email */}

            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Email
              </label>

              <input
                type="email"
                value={email}
                onChange={(event) =>
                  setEmail(event.target.value)
                }
                placeholder="Enter your email"
                required
                className="w-full rounded-xl border border-slate-300 px-4 py-3 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
              />

            </div>


            {/* Password */}

            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Password
              </label>

              <input
                type="password"
                value={password}
                onChange={(event) =>
                  setPassword(event.target.value)
                }
                placeholder="Create a password"
                required
                className="w-full rounded-xl border border-slate-300 px-4 py-3 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
              />

              <p className="mt-1 text-xs text-slate-400">
                Minimum 6 characters
              </p>

            </div>


            {/* Confirm Password */}

            <div>

              <label className="mb-2 block text-sm font-semibold text-slate-700">
                Confirm Password
              </label>

              <input
                type="password"
                value={confirmPassword}
                onChange={(event) =>
                  setConfirmPassword(event.target.value)
                }
                placeholder="Confirm your password"
                required
                className="w-full rounded-xl border border-slate-300 px-4 py-3 outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
              />

            </div>


            {/* Submit */}

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-teal-500 py-3 font-bold text-white transition hover:bg-teal-400 disabled:cursor-not-allowed disabled:opacity-60"
            >

              {loading
                ? 'Creating Account...'
                : 'Create Account'}

            </button>

          </form>


          {/* Login Link */}

          <div className="mt-7 text-center">

            <p className="text-sm text-slate-500">

              Already have an account?

              <Link
                to="/login"
                className="ml-1 font-bold text-teal-600 hover:text-teal-700"
              >
                Sign In
              </Link>

            </p>

          </div>

          <p className="mt-4 text-center text-sm text-slate-500">Are you a doctor? <Link to="/doctor-signup" className="font-bold text-teal-700 hover:underline">Register as a doctor</Link></p>

        </div>

      </div>

    </div>
  )
}

export default Signup