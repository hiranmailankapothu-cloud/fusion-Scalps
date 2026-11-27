import { useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import axios from 'axios'
import { LogIn } from 'lucide-react'
import { useAuth } from '../context/useAuth'

function Login() {
  const navigate = useNavigate()
  const location = useLocation()
  const { login } = useAuth()

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')

  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (event) => {
    event.preventDefault()

    setError('')
    setLoading(true)

    try {
      const response = await axios.post(
        '/api/auth/login',
        {
          email: email.trim(),
          password,
        }
      )

      const data = response.data

      login({
        user: data.user,
        token: data.access_token,
      })

      navigate('/dashboard', { replace: true })
    } catch (error) {
      console.error('Login error:', error)

      if (error.response?.data?.detail) {
        setError(error.response.data.detail)
      } else {
        setError(
          'Login failed. Please check your email and password.'
        )
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-white pt-24">

      <div className="mx-auto flex min-h-[calc(100vh-6rem)] max-w-6xl items-center justify-center px-6 py-12">

        <div className="w-full max-w-md rounded-3xl bg-white p-8 shadow-2xl">

          {/* Icon */}

          <div className="mb-6 flex justify-center">

            <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-teal-50">

              <LogIn className="h-8 w-8 text-teal-500" />

            </div>

          </div>


          {/* Heading */}

          <div className="mb-8 text-center">

            <h1 className="text-3xl font-bold text-slate-900">
              Welcome Back
            </h1>

            <p className="mt-2 text-slate-500">
              Sign in to Fusion Scalp
            </p>

          </div>


          {location.state?.message && <div className="mb-5 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-700">{location.state.message}</div>}

          {/* Error */}

          {error && (

            <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-600">

              {error}

            </div>

          )}


          {/* Form */}

          <form
            onSubmit={handleSubmit}
            className="space-y-5"
          >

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
                placeholder="Enter your password"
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
                ? 'Signing In...'
                : 'Sign In'}

            </button>

          </form>


          {/* Signup */}

          <div className="mt-7 text-center">

            <p className="text-sm text-slate-500">

              Don't have an account?

              <Link
                to="/signup"
                className="ml-1 font-bold text-teal-600 hover:text-teal-700"
              >
                Create Account
              </Link>

            </p>

          </div>

          <p className="mt-4 text-center text-sm text-slate-500">Are you a doctor? <Link to="/doctor-signup" className="font-bold text-teal-700 hover:underline">Register here</Link></p>

        </div>

      </div>

    </div>
  )
}

export default Login