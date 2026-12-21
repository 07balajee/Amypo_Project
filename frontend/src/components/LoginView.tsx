import { useEffect, useState, type FormEvent } from 'react'
import { motion } from 'framer-motion'
import {
  ArrowLeft,
  ArrowRight,
  Cpu,
  GraduationCap,
  Lock,
  ShieldCheck,
  UserCog,
} from 'lucide-react'
import { login } from '../api'
import type { AuthUser } from '../types'
import { FloatingRobot } from './FloatingRobot'
import { ThemeToggle } from './ThemeToggle'

interface Props {
  theme: 'light' | 'dark'
  onToggleTheme: () => void
  onBackHome: () => void
  initialPreset?: { userId: string; passcode: string } | null
  onAuthenticated: (user: AuthUser) => void
}

const STAFF_THOUGHTS = [
  'Unlocking live RAM, CPU, and quota gauges…',
  'Inspecting route_log & INR savings vs cloud…',
  'Ready for Scenario Trace & Manual Override!',
]

const STUDENT_THOUGHTS = [
  'Checking your own CGPA & attendance safely…',
  'Verifying Zoho & TCS eligibility cutoffs…',
  'Every college rule answer cites [S1] sources!',
]

export function LoginView({
  theme,
  onToggleTheme,
  onBackHome,
  initialPreset,
  onAuthenticated,
}: Props) {
  const [userId, setUserId] = useState(initialPreset?.userId || '')
  const [passcode, setPasscode] = useState(initialPreset?.passcode || '')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (initialPreset) {
      setUserId(initialPreset.userId)
      setPasscode(initialPreset.passcode)
    }
  }, [initialPreset])

  async function handleSubmit(e: FormEvent) {
    e.preventDefault()
    if (!userId.trim() || !passcode) {
      setError('Enter both User ID and Passcode.')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const auth = await login(userId, passcode)
      onAuthenticated(auth)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign-in failed')
    } finally {
      setLoading(false)
    }
  }

  function fillPreset(uid: string, pass: string) {
    setUserId(uid)
    setPasscode(pass)
    setError(null)
  }

  const isStaffSelected = userId.toLowerCase().startsWith('staff')

  return (
    <div className="min-h-screen bg-white dark:bg-black bg-subtle-light dark:bg-subtle-dark text-zinc-900 dark:text-zinc-100 flex flex-col justify-between p-4 sm:p-8 transition-colors duration-300">
      {/* Top Bar */}
      <div className="max-w-5xl w-full mx-auto flex items-center justify-between">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onBackHome}
            className="inline-flex items-center gap-1.5 rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] hover:border-zinc-400 dark:hover:border-zinc-600 px-3.5 py-2 text-xs font-medium transition-colors"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Home
          </button>
          <div className="flex items-center gap-2">
            <div className="h-8 w-8 rounded-xl bg-zinc-900 dark:bg-white text-white dark:text-black flex items-center justify-center">
              <Cpu className="h-4 w-4" />
            </div>
            <span className="text-sm font-semibold tracking-tight hidden sm:inline">AMYPO AI</span>
          </div>
        </div>
        <ThemeToggle theme={theme} onToggle={onToggleTheme} compact />
      </div>

      {/* Center Layout: Floating Robot on Left + Clean Form on Right */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.28 }}
        className="max-w-5xl w-full mx-auto my-6 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center"
      >
        {/* Left: Backgroundless Floating Robot */}
        <div className="lg:col-span-5 flex flex-col items-center justify-center py-4">
          <FloatingRobot
            size="md"
            showThoughts
            thoughts={isStaffSelected ? STAFF_THOUGHTS : STUDENT_THOUGHTS}
          />
          <div className="mt-4 inline-flex items-center gap-1.5 text-xs text-zinc-500 dark:text-zinc-400 font-mono">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
            HMAC-SHA256 Role Access Control
          </div>
        </div>

        {/* Right: Clean Pure-Black / Pure-White Sign-In Card */}
        <div className="lg:col-span-7 surface-card rounded-3xl p-6 sm:p-8 space-y-5">
          <div>
            <h1 className="text-xl font-bold tracking-tight">Sign in to AMYPO</h1>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">
              Choose a role preset or enter your campus credentials.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <button
              type="button"
              onClick={() => fillPreset('staff_placement', 'staff123')}
              className={`flex items-center gap-2.5 rounded-2xl border p-3 text-left transition-all ${
                isStaffSelected
                  ? 'border-[#D97757] bg-[#D97757]/10'
                  : 'border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black hover:border-zinc-400 dark:hover:border-zinc-600'
              }`}
            >
              <div className="h-9 w-9 rounded-xl bg-zinc-100 dark:bg-zinc-900 flex items-center justify-center text-[#D97757] shrink-0">
                <UserCog className="h-4 w-4" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-bold">Staff Console</div>
                <div className="text-[11px] font-mono text-zinc-500 truncate">staff_placement</div>
              </div>
            </button>

            <button
              type="button"
              onClick={() => fillPreset('S2023CS041', 'student123')}
              className={`flex items-center gap-2.5 rounded-2xl border p-3 text-left transition-all ${
                userId === 'S2023CS041'
                  ? 'border-emerald-500 bg-emerald-500/10'
                  : 'border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black hover:border-zinc-400 dark:hover:border-zinc-600'
              }`}
            >
              <div className="h-9 w-9 rounded-xl bg-zinc-100 dark:bg-zinc-900 flex items-center justify-center text-emerald-500 shrink-0">
                <GraduationCap className="h-4 w-4" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-bold">Student Portal</div>
                <div className="text-[11px] font-mono text-zinc-500 truncate">S2023CS041</div>
              </div>
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-zinc-700 dark:text-zinc-300 mb-1.5">
                User ID
              </label>
              <input
                type="text"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                placeholder="staff_placement or S2023CS041"
                className="w-full rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black px-3.5 py-2.5 text-sm outline-none focus:border-[#D97757] transition-colors"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-zinc-700 dark:text-zinc-300 mb-1.5">
                Passcode
              </label>
              <div className="relative">
                <Lock className="h-4 w-4 text-zinc-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  type="password"
                  value={passcode}
                  onChange={(e) => setPasscode(e.target.value)}
                  placeholder="staff123 / student123"
                  className="w-full rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black pl-10 pr-3.5 py-2.5 text-sm outline-none focus:border-[#D97757] transition-colors"
                />
              </div>
            </div>

            {error && (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-600 dark:text-rose-400">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full inline-flex items-center justify-center gap-2 rounded-full bg-[#D97757] hover:bg-[#c86646] disabled:opacity-60 text-white font-semibold text-sm py-3 shadow-sm transition-all"
            >
              <span>{loading ? 'Verifying…' : 'Continue'}</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <div className="pt-3 border-t border-zinc-200 dark:border-zinc-800 text-[11px] text-zinc-500">
            Local passcodes: <span className="font-mono">staff123</span> (Staff) ·{' '}
            <span className="font-mono">student123</span> (Student)
          </div>
        </div>
      </motion.div>

      <div className="max-w-5xl w-full mx-auto text-center text-[11px] text-zinc-500">
        AMYPO Local AI Platform
      </div>
    </div>
  )
}
