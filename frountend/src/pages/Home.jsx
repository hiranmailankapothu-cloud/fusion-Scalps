import { ArrowRight, ChevronDown } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useAuth } from '../context/useAuth'
import heroImage from '../assets/hero-bg.jpg'

function Home() {
  const { user } = useAuth()
  const destination = user?.role === 'patient' ? '/analysis' : '/dashboard'
  const actionLabel = user?.role === 'patient' ? 'Start Analysis' : user ? 'Open Dashboard' : 'Get Started'
  return (
    <div className="min-h-screen">

      {/* HERO */}
      <section
        className="relative flex min-h-screen items-center justify-center overflow-hidden bg-cover bg-center"
        style={{
          backgroundImage: `url(${heroImage})`,
        }}
      >

        {/* Dark overlay */}
        <div className="absolute inset-0 bg-slate-950/45" />

        {/* Content */}
        <div className="relative z-10 mx-auto flex w-full max-w-6xl flex-col items-center px-6 pt-20 text-center">

          {/* Small heading */}
          <p className="text-sm font-bold uppercase tracking-[0.4em] text-teal-300 md:text-base">
            AI-POWERED SCALP ANALYSIS
          </p>


          {/* Main heading */}
          <h1 className="mt-8 text-5xl font-bold leading-[1.05] tracking-tight text-white sm:text-6xl md:text-7xl lg:text-[72px]">

            Understand Your Scalp.

            <span className="mt-4 block text-teal-300">
              Care For Your Hair.
            </span>

          </h1>


          {/* Description */}
          <p className="mt-8 max-w-3xl text-lg leading-8 text-white md:text-xl">

            Upload scalp images and get AI-assisted analysis with clear results
            and personalized hair care guidance.

          </p>


          {/* Start Analysis */}
          <Link
            to={destination}
            className="mt-10 flex items-center gap-7 rounded-full bg-teal-500 px-12 py-5 text-xl font-bold text-white shadow-2xl shadow-teal-900/40 transition duration-300 hover:scale-105 hover:bg-teal-400"
          >

            <span>
              {actionLabel}
            </span>

            <ArrowRight
              size={30}
              strokeWidth={2.5}
            />

          </Link>


          {/* Scroll indicator */}
          <div className="mt-16 flex flex-col items-center text-white/80">

            <ChevronDown
              size={30}
              strokeWidth={2}
              className="animate-bounce"
            />

            <span className="mt-2 text-sm">
              Scroll to explore
            </span>

          </div>

        </div>

      </section>

    </div>
  )
}

export default Home