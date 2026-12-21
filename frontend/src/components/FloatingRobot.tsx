import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'

const THOUGHTS = [
  'Scoring complexity in < 5 ms — zero LLM needed…',
  'Semantic cache hit! Saving compute & ₹0.00 cost',
  '74.9% attendance < 75% cutoff — exact SQL wins',
  'RAM below 1,500 MB? Switching route smoothly',
  'Verifying every [S1] citation before replying…',
]

interface Props {
  size?: 'sm' | 'md' | 'lg'
  showThoughts?: boolean
  thoughts?: string[]
}

export function FloatingRobot({ size = 'lg', showThoughts = true, thoughts = THOUGHTS }: Props) {
  const [idx, setIdx] = useState(0)

  useEffect(() => {
    if (!showThoughts) return
    const t = setInterval(() => {
      setIdx((i) => (i + 1) % thoughts.length)
    }, 3400)
    return () => clearInterval(t)
  }, [showThoughts, thoughts.length])

  const dims =
    size === 'sm'
      ? 'w-20 h-24'
      : size === 'md'
        ? 'w-36 h-44'
        : 'w-52 h-60 sm:w-60 sm:h-68'

  return (
    <div className="relative flex flex-col items-center justify-center select-none">
      {/* Pop-up Thought Bubble above head */}
      {showThoughts && (
        <div className="relative mb-2 min-h-[64px] flex flex-col items-center justify-end">
          <AnimatePresence mode="wait">
            <motion.div
              key={idx}
              initial={{ opacity: 0, y: 10, scale: 0.9 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -6, scale: 0.94 }}
              transition={{ type: 'spring', stiffness: 320, damping: 24 }}
              className="relative max-w-[270px] rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#141416] px-4 py-2.5 text-xs font-medium text-zinc-800 dark:text-zinc-100 shadow-lg shadow-black/5 dark:shadow-black/60 text-center leading-snug"
            >
              <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#D97757] mr-2 align-middle animate-pulse" />
              {thoughts[idx]}
            </motion.div>
          </AnimatePresence>

          {/* Thought trail dots */}
          <motion.div
            animate={{ opacity: [0.4, 1, 0.4], y: [0, -2, 0] }}
            transition={{ duration: 2.2, repeat: Infinity }}
            className="flex flex-col items-center gap-1 mt-1.5"
          >
            <span className="w-2.5 h-2.5 rounded-full border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-[#141416]" />
            <span className="w-1.5 h-1.5 rounded-full border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-[#141416] mr-3" />
          </motion.div>
        </div>
      )}

      {/* Floating 3D-Shaded Transparent SVG Robot */}
      <motion.div
        animate={{ y: [0, -10, 0] }}
        transition={{ duration: 4.2, repeat: Infinity, ease: 'easeInOut' }}
        className="relative flex items-center justify-center"
      >
        <svg
          viewBox="0 0 220 240"
          className={`${dims} drop-shadow-[0_18px_28px_rgba(0,0,0,0.22)] dark:drop-shadow-[0_18px_36px_rgba(217,119,87,0.14)]`}
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          aria-label="AMYPO Floating AI Assistant"
        >
          <defs>
            <linearGradient id="shellGrad" x1="40" y1="20" x2="180" y2="210" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#FFFFFF" />
              <stop offset="55%" stopColor="#E4E4E7" />
              <stop offset="100%" stopColor="#A1A1AA" />
            </linearGradient>
            <linearGradient id="metalGrad" x1="60" y1="100" x2="160" y2="200" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#3F3F46" />
              <stop offset="50%" stopColor="#27272A" />
              <stop offset="100%" stopColor="#18181B" />
            </linearGradient>
            <linearGradient id="visorGrad" x1="60" y1="45" x2="160" y2="105" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#18181B" />
              <stop offset="100%" stopColor="#09090B" />
            </linearGradient>
            <linearGradient id="accentGlow" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#F59E0B" />
              <stop offset="100%" stopColor="#D97757" />
            </linearGradient>
          </defs>

          {/* Antenna */}
          <line x1="110" y1="24" x2="110" y2="12" stroke="#71717A" strokeWidth="4" strokeLinecap="round" />
          <circle cx="110" cy="10" r="5" fill="url(#accentGlow)" />

          {/* Ear pods */}
          <rect x="42" y="60" width="12" height="28" rx="6" fill="url(#metalGrad)" />
          <rect x="166" y="60" width="12" height="28" rx="6" fill="url(#metalGrad)" />
          <circle cx="46" cy="74" r="3" fill="#D97757" />
          <circle cx="174" cy="74" r="3" fill="#D97757" />

          {/* Head */}
          <rect x="52" y="24" width="116" height="90" rx="44" fill="url(#shellGrad)" />
          {/* Specular highlight on head */}
          <ellipse cx="92" cy="36" rx="28" ry="8" fill="#FFFFFF" opacity="0.7" />

          {/* Visor Screen */}
          <rect x="64" y="42" width="92" height="54" rx="24" fill="url(#visorGrad)" />
          <rect x="66" y="44" width="88" height="50" rx="22" stroke="#3F3F46" strokeWidth="1" />

          {/* Blinking Expressive Eyes */}
          <motion.g
            animate={{ scaleY: [1, 1, 0.1, 1, 1] }}
            transition={{ duration: 4.5, repeat: Infinity, times: [0, 0.46, 0.5, 0.54, 1] }}
            style={{ transformOrigin: '110px 69px' }}
          >
            <path d="M81 71 C84 61, 96 61, 99 71" stroke="#F4F4F5" strokeWidth="4.5" strokeLinecap="round" />
            <path d="M121 71 C124 61, 136 61, 139 71" stroke="#F4F4F5" strokeWidth="4.5" strokeLinecap="round" />
          </motion.g>

          {/* Neck */}
          <rect x="96" y="112" width="28" height="12" rx="5" fill="url(#metalGrad)" />

          {/* Torso */}
          <path d="M68 124 C68 118, 152 118, 152 124 L144 190 C140 208, 80 208, 76 190 Z" fill="url(#shellGrad)" />
          {/* Chest Core */}
          <path d="M84 134 C84 128, 136 128, 136 134 L132 162 C130 168, 90 168, 88 162 Z" fill="url(#metalGrad)" />
          {/* Breathing Core Light */}
          <motion.circle
            cx="110"
            cy="148"
            r="8"
            fill="url(#accentGlow)"
            animate={{ opacity: [0.65, 1, 0.65], scale: [0.95, 1.08, 0.95] }}
            transition={{ duration: 2.5, repeat: Infinity, ease: 'easeInOut' }}
            style={{ transformOrigin: '110px 148px' }}
          />

          {/* Left Arm */}
          <motion.g
            animate={{ rotate: [-3, 3, -3] }}
            transition={{ duration: 3.6, repeat: Infinity, ease: 'easeInOut' }}
            style={{ transformOrigin: '60px 135px' }}
          >
            <rect x="42" y="128" width="18" height="44" rx="9" fill="url(#shellGrad)" />
            <circle cx="51" cy="134" r="6" fill="url(#metalGrad)" />
          </motion.g>

          {/* Right Arm (subtle wave) */}
          <motion.g
            animate={{ rotate: [3, -6, 3] }}
            transition={{ duration: 3.6, repeat: Infinity, ease: 'easeInOut' }}
            style={{ transformOrigin: '160px 135px' }}
          >
            <rect x="160" y="128" width="18" height="44" rx="9" fill="url(#shellGrad)" />
            <circle cx="169" cy="134" r="6" fill="url(#metalGrad)" />
          </motion.g>
        </svg>
      </motion.div>

      {/* Breathing Ground Shadow */}
      <motion.div
        animate={{ scale: [1, 0.86, 1], opacity: [0.28, 0.16, 0.28] }}
        transition={{ duration: 4.2, repeat: Infinity, ease: 'easeInOut' }}
        className="w-28 h-3 rounded-full bg-black/50 dark:bg-black blur-sm -mt-2"
      />
    </div>
  )
}
