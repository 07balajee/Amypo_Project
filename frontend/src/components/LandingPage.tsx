import { motion } from 'framer-motion'
import { ArrowRight, Cpu, GraduationCap, UserCog, WifiOff } from 'lucide-react'
import { FloatingRobot } from './FloatingRobot'
import { ThemeToggle } from './ThemeToggle'

interface Props {
  theme: 'light' | 'dark'
  onToggleTheme: () => void
  onStartLogin: (preset?: { userId: string; passcode: string }) => void
}

export function LandingPage({ theme, onToggleTheme, onStartLogin }: Props) {
  return (
    <div className="min-h-screen bg-white dark:bg-black bg-subtle-light dark:bg-subtle-dark text-zinc-900 dark:text-zinc-100 flex flex-col justify-between transition-colors duration-300">
      {/* Minimal Top Bar */}
      <header className="w-full max-w-6xl mx-auto px-5 sm:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="h-8 w-8 rounded-xl bg-zinc-900 dark:bg-white text-white dark:text-black flex items-center justify-center">
            <Cpu className="h-4 w-4" />
          </div>
          <span className="text-sm font-semibold tracking-tight">AMYPO AI</span>
        </div>

        <div className="flex items-center gap-2.5">
          <ThemeToggle theme={theme} onToggle={onToggleTheme} compact />
          <button
            type="button"
            onClick={() => onStartLogin()}
            className="inline-flex items-center gap-1.5 rounded-full bg-zinc-900 hover:bg-zinc-800 dark:bg-white dark:hover:bg-zinc-200 text-white dark:text-black text-xs font-semibold px-4 py-2 transition-colors"
          >
            <span>Sign In</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {/* Clean Single-Screen Hero */}
      <main className="w-full max-w-6xl mx-auto px-5 sm:px-8 py-6 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        {/* Left: Crisp Claude-inspired Editorial Copy */}
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="lg:col-span-7 space-y-6"
        >
          <div className="inline-flex items-center gap-2 rounded-full border border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-[#0D0D0F] px-3 py-1 text-xs font-medium text-zinc-600 dark:text-zinc-300">
            <WifiOff className="h-3.5 w-3.5 text-[#D97757]" />
            Self-Hosted Offline AI · PS1 Router + PS7 Campus Q&amp;A
          </div>

          <h1 className="text-4xl sm:text-5xl lg:text-6xl font-bold tracking-tight leading-[1.08]">
            Route smartly.{' '}
            <span className="text-[#D97757]">Answer truthfully.</span>
          </h1>

          <p className="text-sm sm:text-base text-zinc-600 dark:text-zinc-400 max-w-lg leading-relaxed">
            A low-cost request router and grounded campus Q&amp;A system running offline inside 8 GB
            RAM — zero hallucinations, scoped semantic caching, and real-time resource awareness.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              type="button"
              onClick={() => onStartLogin({ userId: 'staff_placement', passcode: 'staff123' })}
              className="inline-flex items-center gap-2 rounded-full bg-[#D97757] hover:bg-[#c86646] text-white text-sm font-semibold px-6 py-3 shadow-sm transition-all hover:-translate-y-0.5"
            >
              <UserCog className="h-4 w-4" />
              <span>Staff Console</span>
              <ArrowRight className="h-4 w-4" />
            </button>

            <button
              type="button"
              onClick={() => onStartLogin({ userId: 'S2023CS041', passcode: 'student123' })}
              className="inline-flex items-center gap-2 rounded-full border border-zinc-300 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] hover:border-zinc-500 dark:hover:border-zinc-600 text-sm font-semibold px-6 py-3 transition-all hover:-translate-y-0.5"
            >
              <GraduationCap className="h-4 w-4 text-emerald-500" />
              <span>Student Chat</span>
            </button>
          </div>

          {/* Ultra-clean Inline Metrics */}
          <div className="flex flex-wrap items-center gap-x-8 gap-y-3 pt-4 border-t border-zinc-200/80 dark:border-zinc-800/80">
            <div>
              <div className="text-xl font-bold font-mono">94.8%</div>
              <div className="text-xs text-zinc-500 dark:text-zinc-400">Routing accuracy</div>
            </div>
            <div>
              <div className="text-xl font-bold font-mono text-emerald-600 dark:text-emerald-400">
                71.4%
              </div>
              <div className="text-xs text-zinc-500 dark:text-zinc-400">Cost reduction</div>
            </div>
            <div>
              <div className="text-xl font-bold font-mono">5.28 GB</div>
              <div className="text-xs text-zinc-500 dark:text-zinc-400">Peak model RAM</div>
            </div>
          </div>
        </motion.div>

        {/* Right: Floating Backgroundless Robot with Thought Bubbles */}
        <motion.div
          initial={{ opacity: 0, scale: 0.96 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.4, delay: 0.08 }}
          className="lg:col-span-5 flex items-center justify-center py-4"
        >
          <FloatingRobot size="lg" showThoughts />
        </motion.div>
      </main>

      {/* Quiet Footer */}
      <footer className="w-full max-w-6xl mx-auto px-5 sm:px-8 py-5 flex items-center justify-between text-[11px] text-zinc-500 dark:text-zinc-500">
        <span>AMYPO Local AI Platform</span>
        <span>Offline-First · Parameterized SQL · Verified RAG</span>
      </footer>
    </div>
  )
}
