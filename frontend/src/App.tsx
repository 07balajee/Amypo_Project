import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  Cpu,
  Home,
  LayoutDashboard,
  LogOut,
  Menu,
  MessageSquare,
  SlidersHorizontal,
  WifiOff,
  X,
} from 'lucide-react'
import { fetchMe } from './api'
import type { AuthUser } from './types'
import { ThemeToggle } from './components/ThemeToggle'
import { FloatingRobot } from './components/FloatingRobot'
import { LandingPage } from './components/LandingPage'
import { LoginView } from './components/LoginView'
import { OverviewPage } from './components/OverviewPage'
import { SimulatorPage } from './components/SimulatorPage'
import { ChatPage } from './components/ChatPage'

type Tab = 'overview' | 'simulator' | 'chat'

const THEME_KEY = 'amypo_theme'
const AUTH_KEY = 'amypo_auth'

export default function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem(THEME_KEY)
    return saved === 'light' ? 'light' : 'dark'
  })
  const [user, setUser] = useState<AuthUser | null>(() => {
    try {
      const raw = localStorage.getItem(AUTH_KEY)
      return raw ? (JSON.parse(raw) as AuthUser) : null
    } catch {
      return null
    }
  })
  const [screen, setScreen] = useState<'landing' | 'login'>('landing')
  const [loginPreset, setLoginPreset] = useState<{ userId: string; passcode: string } | null>(null)
  const [tab, setTab] = useState<Tab>('overview')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'dark') {
      root.classList.add('dark')
    } else {
      root.classList.remove('dark')
    }
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])

  useEffect(() => {
    if (!user) return
    if (user.role === 'student') {
      setTab('chat')
    }
    fetchMe(user.token).catch(() => {
      localStorage.removeItem(AUTH_KEY)
      setUser(null)
    })
  }, [user?.token])

  function handleAuth(next: AuthUser) {
    localStorage.setItem(AUTH_KEY, JSON.stringify(next))
    setUser(next)
    setTab(next.role === 'staff' ? 'overview' : 'chat')
  }

  function handleLogout() {
    localStorage.removeItem(AUTH_KEY)
    setUser(null)
    setScreen('landing')
  }

  function toggleTheme() {
    setTheme((t) => (t === 'dark' ? 'light' : 'dark'))
  }

  if (!user) {
    if (screen === 'landing') {
      return (
        <LandingPage
          theme={theme}
          onToggleTheme={toggleTheme}
          onStartLogin={(preset) => {
            setLoginPreset(preset || null)
            setScreen('login')
          }}
        />
      )
    }
    return (
      <LoginView
        theme={theme}
        onToggleTheme={toggleTheme}
        onBackHome={() => setScreen('landing')}
        initialPreset={loginPreset}
        onAuthenticated={handleAuth}
      />
    )
  }

  const navItems: { id: Tab; label: string; icon: React.ReactNode; staffOnly?: boolean }[] = [
    { id: 'overview', label: 'Overview & Telemetry', icon: <LayoutDashboard className="h-4 w-4" />, staffOnly: true },
    { id: 'simulator', label: 'Resource Simulator', icon: <SlidersHorizontal className="h-4 w-4" />, staffOnly: true },
    { id: 'chat', label: 'Interactive Chat', icon: <MessageSquare className="h-4 w-4" /> },
  ]
  const visibleNav = navItems.filter((n) => !n.staffOnly || user.role === 'staff')

  return (
    <div className="min-h-screen bg-white dark:bg-black bg-subtle-light dark:bg-subtle-dark flex transition-colors duration-300">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex md:w-64 md:flex-col border-r border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-[#08080A] p-4 justify-between shrink-0">
        <div className="space-y-6">
          <div className="flex items-center gap-2.5 px-1">
            <div className="h-9 w-9 rounded-xl bg-zinc-900 dark:bg-white text-white dark:text-black flex items-center justify-center">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight">AMYPO AI</div>
              <div className="text-[11px] text-zinc-500 dark:text-zinc-400">Router + Campus Q&amp;A</div>
            </div>
          </div>

          <nav className="space-y-1 relative">
            {visibleNav.map((item) => {
              const active = tab === item.id
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id)}
                  className={`relative w-full flex items-center gap-2.5 rounded-xl px-3 py-2.5 text-xs font-semibold transition-colors ${
                    active
                      ? 'text-white dark:text-black'
                      : 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200/60 dark:hover:bg-zinc-900'
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="sidebarActivePill"
                      transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                      className="absolute inset-0 rounded-xl bg-zinc-900 dark:bg-white shadow-sm"
                    />
                  )}
                  <span className="relative z-10 flex items-center gap-2.5">
                    {item.icon}
                    <span>{item.label}</span>
                  </span>
                </button>
              )
            })}
          </nav>
        </div>

        <div className="space-y-2.5 pt-4 border-t border-zinc-200 dark:border-zinc-800">
          <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0E0E10] p-2.5 flex items-center gap-2.5">
            <div className="w-10 h-11 flex items-center justify-center shrink-0 overflow-hidden">
              <FloatingRobot size="sm" showThoughts={false} />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center justify-between gap-1">
                <span className="text-xs font-bold truncate">{user.user_id}</span>
                <span className="px-1.5 py-0.5 rounded bg-[#D97757]/15 text-[#D97757] text-[10px] font-mono uppercase">
                  {user.role}
                </span>
              </div>
              <div className="text-[11px] text-zinc-500 dark:text-zinc-400 truncate">
                {user.role === 'staff' ? 'Telemetry & Sim' : 'Scoped Chat'}
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={handleLogout}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl border border-zinc-200 dark:border-zinc-800 hover:border-rose-500/50 hover:text-rose-500 py-2 text-xs font-medium transition-colors"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign Out to Home
          </button>
        </div>
      </aside>

      {/* Mobile Drawer */}
      <AnimatePresence>
        {mobileNavOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-40 bg-black/70 md:hidden"
            onClick={() => setMobileNavOpen(false)}
          >
            <motion.div
              initial={{ x: -240 }}
              animate={{ x: 0 }}
              exit={{ x: -240 }}
              onClick={(e) => e.stopPropagation()}
              className="w-64 h-full bg-white dark:bg-[#08080A] border-r border-zinc-200 dark:border-zinc-800 p-4 flex flex-col justify-between"
            >
              <div className="space-y-4">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-sm">AMYPO AI</span>
                  <button type="button" onClick={() => setMobileNavOpen(false)}>
                    <X className="h-4 w-4" />
                  </button>
                </div>
                <nav className="space-y-1">
                  {visibleNav.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setTab(item.id)
                        setMobileNavOpen(false)
                      }}
                      className={`w-full flex items-center gap-2.5 rounded-xl px-3 py-2.5 text-xs font-semibold ${
                        tab === item.id
                          ? 'bg-zinc-900 dark:bg-white text-white dark:text-black'
                          : 'text-zinc-600 dark:text-zinc-400'
                      }`}
                    >
                      {item.icon}
                      <span>{item.label}</span>
                    </button>
                  ))}
                </nav>
              </div>
              <button
                type="button"
                onClick={handleLogout}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl border border-zinc-200 dark:border-zinc-800 py-2 text-xs font-medium"
              >
                <Home className="h-3.5 w-3.5" />
                Sign Out to Home
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="h-14 border-b border-zinc-200 dark:border-zinc-800 bg-white/85 dark:bg-black/85 backdrop-blur-xl px-4 sm:px-6 flex items-center justify-between gap-3 sticky top-0 z-20">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="md:hidden p-2 rounded-xl border border-zinc-200 dark:border-zinc-800"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="inline-flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-300">
              <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
              <Activity className="h-3.5 w-3.5 text-emerald-500 hidden sm:inline" />
              <span className="font-medium">PS1 + PS7 Online</span>
              <span className="hidden sm:inline-flex items-center gap-1 rounded-md bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 px-2 py-0.5 text-[11px] font-mono text-zinc-500 dark:text-zinc-400">
                <WifiOff className="h-3 w-3" />
                Offline-First
              </span>
            </div>
          </div>

          <ThemeToggle theme={theme} onToggle={toggleTheme} compact />
        </header>

        {/* Active View */}
        <main className="flex-1 p-4 sm:p-6 overflow-y-auto">
          <AnimatePresence mode="wait">
            <motion.div
              key={tab}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.18 }}
              className="max-w-6xl mx-auto"
            >
              {tab === 'overview' && user.role === 'staff' && <OverviewPage token={user.token} />}
              {tab === 'simulator' && user.role === 'staff' && <SimulatorPage token={user.token} />}
              {tab === 'chat' && <ChatPage user={user} />}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  )
}
