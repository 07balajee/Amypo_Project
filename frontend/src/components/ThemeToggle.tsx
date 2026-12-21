import { motion, AnimatePresence } from 'framer-motion'
import { Moon, Sun } from 'lucide-react'

interface Props {
  theme: 'light' | 'dark'
  onToggle: () => void
  compact?: boolean
}

export function ThemeToggle({ theme, onToggle, compact = false }: Props) {
  const isDark = theme === 'dark'
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-label="Toggle light and dark theme"
      className={`inline-flex items-center gap-2 rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#111113] hover:border-zinc-400 dark:hover:border-zinc-600 text-zinc-700 dark:text-zinc-200 transition-colors ${
        compact ? 'p-2' : 'px-3.5 py-2 text-xs font-medium'
      }`}
    >
      <div className="relative h-4 w-4 flex items-center justify-center">
        <AnimatePresence mode="wait" initial={false}>
          {isDark ? (
            <motion.span
              key="sun"
              initial={{ rotate: -90, scale: 0.6, opacity: 0 }}
              animate={{ rotate: 0, scale: 1, opacity: 1 }}
              exit={{ rotate: 90, scale: 0.6, opacity: 0 }}
              transition={{ duration: 0.18 }}
              className="text-amber-400"
            >
              <Sun className="h-4 w-4" />
            </motion.span>
          ) : (
            <motion.span
              key="moon"
              initial={{ rotate: 90, scale: 0.6, opacity: 0 }}
              animate={{ rotate: 0, scale: 1, opacity: 1 }}
              exit={{ rotate: -90, scale: 0.6, opacity: 0 }}
              transition={{ duration: 0.18 }}
              className="text-zinc-800"
            >
              <Moon className="h-4 w-4" />
            </motion.span>
          )}
        </AnimatePresence>
      </div>
      {!compact && <span>{isDark ? 'Light' : 'Dark'}</span>}
    </button>
  )
}
