import { useEffect, useRef, useState, type FormEvent } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  AlertTriangle,
  BookOpen,
  Bot,
  ChevronDown,
  ChevronUp,
  Plus,
  Send,
  ShieldCheck,
  Sparkles,
  User,
  Zap,
} from 'lucide-react'
import { fetchResourceStatus, sendChat, streamChat } from '../api'
import type { AuthUser, ResourceStatus, SourceItem } from '../types'
import { FloatingRobot } from './FloatingRobot'

interface Props {
  user: AuthUser
}

interface ChatItem {
  id: string
  role: 'user' | 'assistant'
  content: string
  mode?: 'qa' | 'router'
  routed_to?: string | null
  reasoning?: string | null
  latency_ms?: number
  estimated_cost?: number
  confidence?: number | null
  sources?: SourceItem[]
  path?: string
  intent?: string
  fallback_to_model?: boolean
}

const STARTER_PROMPTS = [
  { label: 'Check Zoho eligibility', text: 'Am I eligible for Zoho SDE?', mode: 'qa' as const },
  { label: 'Attendance rule (70%)', text: 'What happens if my attendance is 70%?', mode: 'qa' as const },
  { label: 'Direct Router (Low)', text: 'Define operating system in one line.', mode: 'router' as const },
  {
    label: 'Direct Router (High)',
    text: 'Design a URL shortener. Cover the data model, API endpoints, scaling strategy and failure handling in detail.',
    mode: 'router' as const,
  },
]

const PIPELINE_STEPS = ['Classify', 'Cache', 'Snapshot', 'Execute', 'Verify']

function makeConvId() {
  return `ui-${Math.random().toString(36).slice(2, 10)}`
}

export function ChatPage({ user }: Props) {
  const [mode, setMode] = useState<'qa' | 'router'>('qa')
  const [hint, setHint] = useState<'auto' | 'low' | 'medium' | 'high'>('auto')
  const [convId, setConvId] = useState<string>(makeConvId)
  const [messages, setMessages] = useState<ChatItem[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [activePipe, setActivePipe] = useState(0)
  const [openSources, setOpenSources] = useState<Record<string, boolean>>({})
  const [resStatus, setResStatus] = useState<ResourceStatus | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let alive = true
    const load = () => {
      fetchResourceStatus()
        .then((s) => {
          if (alive) setResStatus(s)
        })
        .catch(() => {})
    }
    load()
    const timer = setInterval(load, 4000)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [])

  function scrollToBottom() {
    setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: 'smooth' }), 30)
  }

  function handleNewChat() {
    setMessages([])
    setConvId(makeConvId())
  }

  async function submitPrompt(text: string, forcedMode?: 'qa' | 'router') {
    const trimmed = text.trim()
    if (!trimmed || busy) return
    const useMode = forcedMode || mode
    if (forcedMode) setMode(forcedMode)

    const userMsg: ChatItem = { id: `u-${Date.now()}`, role: 'user', content: trimmed }
    const assistantId = `a-${Date.now()}`
    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setBusy(true)
    setActivePipe(0)
    scrollToBottom()

    const pipeTimer = setInterval(() => {
      setActivePipe((p) => (p + 1) % PIPELINE_STEPS.length)
    }, 320)

    try {
      if (useMode === 'qa') {
        const res = await sendChat(user.token, {
          message: trimmed,
          mode: 'qa',
          conversation_id: convId,
        })
        const m = (res.meta || {}) as Record<string, unknown>
        setMessages((prev) => [
          ...prev,
          {
            id: assistantId,
            role: 'assistant',
            content: res.answer,
            mode: res.mode,
            routed_to: res.routed_to,
            reasoning: res.reasoning,
            latency_ms: res.latency_ms,
            estimated_cost: res.estimated_cost,
            confidence: res.confidence,
            sources: res.sources || [],
            path: String(m.path || ''),
            intent: String(m.intent || ''),
            fallback_to_model: Boolean(m.fallback_to_model),
          },
        ])
      } else {
        setMessages((prev) => [
          ...prev,
          { id: assistantId, role: 'assistant', content: '', mode: 'router' },
        ])
        const finalRes = await streamChat(
          user.token,
          {
            message: trimmed,
            mode: 'router',
            complexity_hint: hint === 'auto' ? null : hint,
            conversation_id: convId,
          },
          (delta) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, content: m.content + delta } : m)),
            )
            scrollToBottom()
          },
        )
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: finalRes.answer || m.content || '(empty)',
                  routed_to: finalRes.routed_to,
                  reasoning: finalRes.reasoning,
                  latency_ms: finalRes.latency_ms,
                  estimated_cost: finalRes.estimated_cost,
                }
              : m,
          ),
        )
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Request failed'
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== assistantId),
        { id: `err-${Date.now()}`, role: 'assistant', content: `Error: ${msg}` },
      ])
    } finally {
      clearInterval(pipeTimer)
      setBusy(false)
      scrollToBottom()
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault()
    submitPrompt(input)
  }

  return (
    <div className="flex flex-col h-[calc(100vh-7.5rem)] max-w-4xl mx-auto">
      {/* Top Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-zinc-200 dark:border-zinc-800">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] p-1">
            <button
              type="button"
              onClick={() => setMode('qa')}
              className={`px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors ${
                mode === 'qa'
                  ? 'bg-zinc-900 dark:bg-white text-white dark:text-black'
                  : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white'
              }`}
            >
              Q&amp;A + Auto Model
            </button>
            <button
              type="button"
              onClick={() => setMode('router')}
              className={`px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors ${
                mode === 'router'
                  ? 'bg-zinc-900 dark:bg-white text-white dark:text-black'
                  : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white'
              }`}
            >
              Router Stream (PS1)
            </button>
          </div>

          {mode === 'router' && (
            <select
              value={hint}
              onChange={(e) => setHint(e.target.value as typeof hint)}
              className="rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] px-3 py-1.5 text-xs font-medium outline-none"
            >
              <option value="auto">Hint: Auto</option>
              <option value="low">Hint: Low</option>
              <option value="medium">Hint: Medium</option>
              <option value="high">Hint: High</option>
            </select>
          )}
        </div>

        <div className="flex items-center gap-2">
          {resStatus && resStatus.ram_available_mb < 1500 && (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] font-mono text-amber-600 dark:text-amber-400">
              <AlertTriangle className="h-3 w-3" />
              RAM {resStatus.ram_available_mb.toFixed(0)} MB (&lt;1500) · Local Paused
            </span>
          )}
          {resStatus && resStatus.bandwidth_kbps < 64 && (
            <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-[11px] font-mono text-rose-500">
              <AlertTriangle className="h-3 w-3" />
              BW {resStatus.bandwidth_kbps.toFixed(0)} kbps (&lt;64) · Cloud Paused
            </span>
          )}
          <span className="hidden sm:inline-block text-[11px] font-mono text-zinc-500">
            thread: {convId}
          </span>
          <button
            type="button"
            onClick={handleNewChat}
            className="inline-flex items-center gap-1.5 rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] hover:border-zinc-400 dark:hover:border-zinc-600 px-3.5 py-1.5 text-xs font-medium transition-colors"
          >
            <Plus className="h-3.5 w-3.5" />
            New Chat
          </button>
        </div>
      </div>

      {/* Live Pipeline Pulse Strip */}
      <AnimatePresence>
        {busy && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            className="overflow-hidden"
          >
            <div className="mt-2.5 rounded-xl border border-[#D97757]/30 bg-[#D97757]/10 px-3 py-2 flex items-center justify-between gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 font-medium text-[#D97757]">
                <Sparkles className="h-3.5 w-3.5 animate-pulse" />
                Live Pipeline:
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                {PIPELINE_STEPS.map((label, idx) => (
                  <span
                    key={label}
                    className={`px-2 py-0.5 rounded-md text-[11px] font-mono transition-colors ${
                      idx === activePipe
                        ? 'bg-[#D97757] text-white'
                        : 'bg-white/70 dark:bg-black text-zinc-500 dark:text-zinc-400'
                    }`}
                  >
                    {label}
                  </span>
                ))}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto py-4 space-y-4 pr-1">
        {messages.length === 0 ? (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className="h-full flex flex-col items-center justify-center text-center px-4 space-y-4"
          >
            <FloatingRobot size="md" showThoughts={false} />
            <div className="space-y-1 max-w-md">
              <h2 className="text-base font-bold">How can I help you today?</h2>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Signed in as <span className="font-mono font-semibold">{user.user_id}</span> ({user.role}).
                Pick a sample below or ask anything.
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full max-w-xl">
              {STARTER_PROMPTS.map((sp) => (
                <motion.button
                  key={sp.label}
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.99 }}
                  type="button"
                  onClick={() => submitPrompt(sp.text, sp.mode)}
                  className="text-left surface-card hover:border-[#D97757] rounded-2xl p-3.5 transition-colors"
                >
                  <div className="text-xs font-semibold flex items-center justify-between">
                    <span>{sp.label}</span>
                    <span className="text-[10px] font-mono uppercase text-[#D97757]">{sp.mode}</span>
                  </div>
                  <div className="text-[11px] text-zinc-500 dark:text-zinc-400 truncate mt-0.5">
                    {sp.text}
                  </div>
                </motion.button>
              ))}
            </div>
          </motion.div>
        ) : (
          messages.map((m) => (
            <motion.div
              key={m.id}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.18 }}
              className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              {m.role === 'assistant' && (
                <div className="h-8 w-8 rounded-xl bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 flex items-center justify-center text-[#D97757] shrink-0 mt-0.5">
                  <Bot className="h-4 w-4" />
                </div>
              )}

              <div
                className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm space-y-2.5 ${
                  m.role === 'user'
                    ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-black'
                    : 'surface-card'
                }`}
              >
                <div className="whitespace-pre-wrap leading-relaxed">{m.content}</div>

                {m.role === 'assistant' && (m.routed_to || m.path || m.reasoning) && (
                  <div className="pt-2 border-t border-zinc-200 dark:border-zinc-800 space-y-2">
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                      {m.routed_to && (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#D97757]/15 text-[#D97757] border border-[#D97757]/30">
                          <Zap className="h-3 w-3" />
                          {m.routed_to}
                        </span>
                      )}
                      {m.path && (
                        <span className="px-2 py-0.5 rounded-md bg-zinc-100 dark:bg-zinc-900 text-zinc-700 dark:text-zinc-300 border border-zinc-200 dark:border-zinc-800">
                          {m.path}
                          {m.intent ? ` · ${m.intent}` : ''}
                        </span>
                      )}
                      {typeof m.latency_ms === 'number' && m.latency_ms > 0 && (
                        <span className="px-2 py-0.5 rounded-md bg-zinc-100 dark:bg-zinc-900 text-zinc-600 dark:text-zinc-300">
                          {m.latency_ms} ms
                        </span>
                      )}
                      {typeof m.estimated_cost === 'number' && (
                        <span className="px-2 py-0.5 rounded-md bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20">
                          ₹{m.estimated_cost.toFixed(4)}
                        </span>
                      )}
                      {typeof m.confidence === 'number' && m.confidence > 0 && (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-emerald-500/10 text-emerald-600 dark:text-emerald-400">
                          <ShieldCheck className="h-3 w-3" />
                          {(m.confidence * 100).toFixed(0)}% conf
                        </span>
                      )}
                    </div>

                    {m.reasoning && (
                      <div className="text-[11px] text-zinc-500 dark:text-zinc-400 font-mono leading-snug">
                        {m.reasoning}
                      </div>
                    )}

                    {m.sources && m.sources.length > 0 && (
                      <div>
                        <button
                          type="button"
                          onClick={() =>
                            setOpenSources((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                          }
                          className="inline-flex items-center gap-1.5 text-xs font-medium text-[#D97757] hover:underline"
                        >
                          <BookOpen className="h-3.5 w-3.5" />
                          <span>
                            {m.sources.length} Verified Source{m.sources.length > 1 ? 's' : ''}
                          </span>
                          {openSources[m.id] ? (
                            <ChevronUp className="h-3.5 w-3.5" />
                          ) : (
                            <ChevronDown className="h-3.5 w-3.5" />
                          )}
                        </button>

                        {openSources[m.id] && (
                          <div className="mt-2 space-y-1.5">
                            {m.sources.map((src, idx) => (
                              <div
                                key={`${src.record_id}-${idx}`}
                                className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black p-2.5 text-xs"
                              >
                                <div className="font-mono text-[11px] font-semibold text-[#D97757]">
                                  [S{idx + 1}] {src.record_id}
                                </div>
                                <div className="text-zinc-600 dark:text-zinc-300 mt-0.5 leading-snug">
                                  {src.snippet}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {m.role === 'user' && (
                <div className="h-8 w-8 rounded-xl bg-zinc-200 dark:bg-zinc-800 flex items-center justify-center text-zinc-700 dark:text-zinc-200 shrink-0 mt-0.5">
                  <User className="h-4 w-4" />
                </div>
              )}
            </motion.div>
          ))
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input Bar */}
      <form
        onSubmit={handleSubmit}
        className="pt-3 border-t border-zinc-200 dark:border-zinc-800 flex items-center gap-2"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={busy}
          placeholder={
            mode === 'qa'
              ? 'Ask about attendance, grades, Zoho eligibility, or college rules...'
              : 'Send any prompt directly through PS1 Router...'
          }
          className="flex-1 rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] px-4 py-3 text-sm outline-none focus:border-[#D97757] transition-colors"
        />
        <button
          type="submit"
          disabled={busy || !input.trim()}
          className="inline-flex items-center justify-center gap-2 rounded-2xl bg-[#D97757] hover:bg-[#c86646] disabled:opacity-50 text-white px-5 py-3 text-sm font-semibold transition-colors"
        >
          <Send className="h-4 w-4" />
          <span className="hidden sm:inline">{busy ? 'Routing…' : 'Send'}</span>
        </button>
      </form>
    </div>
  )
}
