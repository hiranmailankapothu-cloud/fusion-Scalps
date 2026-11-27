import { useState } from 'react'
import {
  Search,
  ChevronDown,
  ShieldCheck,
  HeartPulse,
  Sparkles,
} from 'lucide-react'

function HairCare() {
  const [search, setSearch] = useState('')
  const [openDisease, setOpenDisease] = useState(null)

  const diseases = [
    {
      name: 'Alopecia Areata',
      symptoms:
        'Sudden, patchy hair loss that can appear as small or large round patches on the scalp.',
      prevention:
        'Manage stress, maintain a balanced diet, and avoid unnecessary scalp irritation.',
      care:
        'Use gentle hair-care products and avoid tight hairstyles. Consult a dermatologist for persistent or worsening hair loss.',
    },
    {
      name: 'Male Pattern Baldness',
      symptoms:
        'Gradual thinning of hair, often beginning around the hairline or crown of the scalp.',
      prevention:
        'Maintain a healthy lifestyle and monitor changes in hair density over time.',
      care:
        'Use gentle hair products and seek professional advice if hair loss continues or progresses.',
    },
    {
      name: 'Psoriasis',
      symptoms:
        'Scalp may become dry, itchy, irritated, and develop visible scales or patches.',
      prevention:
        'Avoid scratching the scalp and identify personal triggers that may worsen symptoms.',
      care:
        'Keep the scalp moisturized and follow treatment recommendations from a healthcare professional.',
    },
    {
      name: 'Seborrheic Dermatitis',
      symptoms:
        'Itching, redness, oily or flaky scales, and dandruff-like buildup on the scalp.',
      prevention:
        'Maintain regular scalp hygiene and avoid products that irritate the scalp.',
      care:
        'Use suitable scalp-cleansing products and follow professional treatment advice when symptoms persist.',
    },
    {
      name: 'Folliculitis',
      symptoms:
        'Small irritated or inflamed bumps around hair follicles that may sometimes be itchy or painful.',
      prevention:
        'Keep the scalp clean and avoid excessive friction or irritation.',
      care:
        'Avoid picking or scratching affected areas and seek professional advice if inflammation continues.',
    },
    {
      name: 'Contact Dermatitis',
      symptoms:
        'Redness, itching, irritation, or rash after contact with an irritating or allergenic product.',
      prevention:
        'Identify and avoid products that cause scalp irritation.',
      care:
        'Stop using the suspected irritating product and seek medical advice if symptoms continue.',
    },
    {
      name: 'Lichen Planus',
      symptoms:
        'Scalp irritation, redness, scaling, and possible hair loss in affected areas.',
      prevention:
        'Monitor changes in the scalp and seek professional evaluation for persistent symptoms.',
      care:
        'Professional diagnosis and treatment are important because scarring hair loss can occur.',
    },
    {
      name: 'Telogen Effluvium',
      symptoms:
        'Increased hair shedding that may occur after stress, illness, major dietary changes, or other triggers.',
      prevention:
        'Maintain adequate nutrition, manage stress, and avoid extreme dietary changes.',
      care:
        'Focus on a balanced diet and identify possible triggers with a healthcare professional.',
    },
    {
      name: 'Tinea Capitis',
      symptoms:
        'Scalp scaling, itching, broken hairs, and patches of hair loss caused by a fungal infection.',
      prevention:
        'Avoid sharing combs, brushes, towels, or other personal items.',
      care:
        'Professional diagnosis and appropriate antifungal treatment are important.',
    },
  ]

  const filteredDiseases = diseases.filter((disease) =>
    disease.name.toLowerCase().includes(search.toLowerCase())
  )

  const toggleDisease = (index) => {
    setOpenDisease(openDisease === index ? null : index)
  }

  return (
    <div className="min-h-screen bg-slate-50">

      {/* Header */}
      <section className="border-b border-slate-200 bg-white px-6 pb-12 pt-32">

        <div className="mx-auto max-w-6xl text-center">

          <p className="text-sm font-bold tracking-[0.3em] text-teal-600">
            HAIR & SCALP CARE
          </p>

          <h1 className="mt-3 text-4xl font-bold text-slate-900 md:text-5xl">
            Hair Care Guide
          </h1>

          <p className="mx-auto mt-4 max-w-2xl text-slate-600">
            Learn about common scalp conditions, their symptoms,
            prevention, and general hair-care guidance.
          </p>

        </div>

      </section>


      {/* Main */}
      <main className="mx-auto max-w-5xl px-6 py-10">

        {/* Search */}
        <div className="relative mx-auto max-w-2xl">

          <Search
            size={20}
            className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-400"
          />

          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search for a scalp condition..."
            className="h-14 w-full rounded-2xl border border-slate-200 bg-white pl-12 pr-5 text-slate-800 shadow-sm outline-none transition focus:border-teal-500 focus:ring-2 focus:ring-teal-100"
          />

        </div>


        {/* Quick Information */}
        <div className="mt-10 grid gap-5 md:grid-cols-3">

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

            <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-teal-100">
              <HeartPulse
                size={24}
                className="text-teal-600"
              />
            </div>

            <h2 className="mt-5 font-bold text-slate-900">
              Know the Symptoms
            </h2>

            <p className="mt-2 text-sm leading-6 text-slate-600">
              Understand common signs associated with different scalp conditions.
            </p>

          </div>


          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

            <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-teal-100">
              <ShieldCheck
                size={24}
                className="text-teal-600"
              />
            </div>

            <h2 className="mt-5 font-bold text-slate-900">
              Prevention
            </h2>

            <p className="mt-2 text-sm leading-6 text-slate-600">
              Follow healthy scalp habits and reduce avoidable irritation.
            </p>

          </div>


          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

            <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-teal-100">
              <Sparkles
                size={24}
                className="text-teal-600"
              />
            </div>

            <h2 className="mt-5 font-bold text-slate-900">
              Hair Care
            </h2>

            <p className="mt-2 text-sm leading-6 text-slate-600">
              Discover general practices for maintaining a healthy scalp and hair.
            </p>

          </div>

        </div>


        {/* Disease List */}
        <div className="mt-10">

          <div className="mb-5 flex items-center justify-between">

            <h2 className="text-2xl font-bold text-slate-900">
              Scalp Conditions
            </h2>

            <span className="text-sm text-slate-500">
              {filteredDiseases.length} conditions
            </span>

          </div>


          <div className="space-y-4">

            {filteredDiseases.map((disease, index) => (

              <div
                key={disease.name}
                className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm"
              >

                {/* Disease heading */}
                <button
                  type="button"
                  onClick={() => toggleDisease(index)}
                  className="flex w-full items-center justify-between px-6 py-5 text-left transition hover:bg-slate-50"
                >

                  <div className="flex items-center gap-4">

                    <div className="flex h-10 w-10 items-center justify-center rounded-full bg-teal-100">

                      <HeartPulse
                        size={19}
                        className="text-teal-600"
                      />

                    </div>

                    <span className="font-bold text-slate-900">
                      {disease.name}
                    </span>

                  </div>

                  <ChevronDown
                    size={20}
                    className={`text-slate-400 transition-transform ${
                      openDisease === index ? 'rotate-180' : ''
                    }`}
                  />

                </button>


                {/* Details */}
                {openDisease === index && (

                  <div className="border-t border-slate-100 px-6 py-6">

                    <div className="grid gap-6 md:grid-cols-3">

                      <div>
                        <h3 className="font-bold text-slate-900">
                          Symptoms
                        </h3>

                        <p className="mt-2 text-sm leading-6 text-slate-600">
                          {disease.symptoms}
                        </p>
                      </div>


                      <div>
                        <h3 className="font-bold text-slate-900">
                          Prevention
                        </h3>

                        <p className="mt-2 text-sm leading-6 text-slate-600">
                          {disease.prevention}
                        </p>
                      </div>


                      <div>
                        <h3 className="font-bold text-slate-900">
                          Hair Care
                        </h3>

                        <p className="mt-2 text-sm leading-6 text-slate-600">
                          {disease.care}
                        </p>
                      </div>

                    </div>

                  </div>

                )}

              </div>

            ))}


            {/* No results */}
            {filteredDiseases.length === 0 && (

              <div className="rounded-2xl border border-slate-200 bg-white px-6 py-16 text-center">

                <Search
                  size={36}
                  className="mx-auto text-slate-300"
                />

                <h3 className="mt-4 font-semibold text-slate-800">
                  No condition found
                </h3>

                <p className="mt-1 text-sm text-slate-500">
                  Try searching with a different name.
                </p>

              </div>

            )}

          </div>

        </div>


        {/* Disclaimer */}
        <div className="mt-10 rounded-2xl border border-teal-100 bg-teal-50 p-5 text-sm leading-6 text-slate-600">

          <strong className="text-slate-800">
            Note:
          </strong>{' '}
          This guide provides general information and hair-care guidance.
          It should not replace professional medical diagnosis or treatment.

        </div>

      </main>

    </div>
  )
}

export default HairCare