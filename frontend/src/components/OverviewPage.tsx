import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cloud,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  RefreshCw,
  Search,
  ShieldAlert,
  TrendingDown,
  Wifi,
  Zap,
} from 'lucide-react'
import { alwaysCloudPriceInr, fetchHealth, fetchResourceStatus, fetchTelemetry } from '../api'
import type { HealthResponse, ResourceStatus, RouteLogRow, QaLogRow } from '../types'

interface Props {
  token: string
}

const ROUTE_STYLES: Record<string, { label: string; badge: string; bar: string }> = {
  local_model: {
    label: 'Local Model',
    badge: 'bg-zinc-900/10 text-zinc-800 dark:bg-white/10 dark:text-zinc-200 border-zinc-400/30',
    bar: 'bg-zinc-800 dark:bg-zinc-200',
  },
  cache: {
    label: 'Semantic / Exact Cache',
    badge: 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/25',
    bar: 'bg-emerald-500',
  },
  cloud_api: {
    label: 'Cloud / Remote Tier',
    badge: 'bg-[#D97757]/15 text-[#D97757] border-[#D97757]/30',
    bar: 'bg-[#D97757]',
  },
  offline_fallback: {
    label: 'Offline Fallback',
    badge: 'bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/25',
    bar: 'bg-rose-500',
  },
}

function percentile(arr: number[], p: number): number {
  if (!arr.length) return 0
  const sorted = [...arr].sort((a, b) => a - b)
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.round((p / 100) * (sorted.length - 1))))
  return sorted[idx]
}

export function OverviewPage({ token }: Props) {
  const [health, setHealth] = useState<{ router: HealthResponse | null; qa: HealthResponse | null }>({
    router: null,
    qa: null,
  })
  const [res, setRes] = useState<ResourceStatus | null>(null)
  const [routes, setRoutes] = useState<RouteLogRow[]>([])
  const [qas, setQas] = useState<QaLogRow[]>([])
  const [search, setSearch] = useState('')
  const [refreshing, setRefreshing] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  async function loadAll() {
    setRefreshing(true)
    try {
      const [h, r, t] = await Promise.all([
        fetchHealth(),
        fetchResourceStatus().catch(() => null),
        fetchTelemetry(token, 200).catch((e) => {
          setErr(e instanceof Error ? e.message : 'Telemetry unavailable')
          return null
        }),
      ])
      setHealth(h)
      if (r) setRes(r)
      if (t) {
        setRoutes(t.routes || [])
        setQas(t.qas || [])
        setErr(null)
      }
    } finally {
      setRefreshing(false)
    }
  }

  useEffect(() => {
    loadAll()
    const timer = setInterval(loadAll, 5000)
    return () => clearInterval(timer)
  }, [token])

  const stats = useMemo(() => {
    const lats = routes.map((r) => Number(r.latency_ms || 0))
    const actualCost = routes.reduce((acc, r) => acc + Number(r.estimated_cost || 0), 0)
    const cloudCost = routes.reduce(
      (acc, r) => acc + alwaysCloudPriceInr(r.tokens_in, r.tokens_out),
      0,
    )
    const savedPct = cloudCost > 0 ? ((cloudCost - actualCost) / cloudCost) * 100 : 0
    const cacheHits = routes.filter((r) => r.routed_to === 'cache').length
    const routeCounts: Record<string, number> = {}
    for (const r of routes) {
      routeCounts[r.routed_to] = (routeCounts[r.routed_to] || 0) + 1
    }
    const intentCounts: Record<string, number> = {}
    let abstained = 0
    let confSum = 0
    let confN = 0
    for (const q of qas) {
      const k = q.intent || 'unknown'
      intentCounts[k] = (intentCounts[k] || 0) + 1
      if (q.abstained) abstained += 1
      if (typeof q.confidence === 'number') {
        confSum += q.confidence
        confN += 1
      }
    }
    return {
      actualCost,
      cloudCost,
      savedPct,
      p50: percentile(lats, 50),
      p95: percentile(lats, 95),
      cacheRate: routes.length ? (cacheHits / routes.length) * 100 : 0,
      routeCounts,
      recentLats: lats.slice(0, 28).reverse(),
      intentCounts,
      abstainRate: qas.length ? (abstained / qas.length) * 100 : 0,
      meanConf: confN ? confSum / confN : 0,
    }
  }, [routes, qas])

  const filteredRoutes = useMemo(() => {
    if (!search.trim()) return routes.slice(0, 30)
    const q = search.toLowerCase()
    return routes
      .filter(
        (r) =>
          r.query.toLowerCase().includes(q) ||
          r.routed_to.toLowerCase().includes(q) ||
          r.reasoning.toLowerCase().includes(q),
      )
      .slice(0, 30)
  }, [routes, search])

  const ramPct = res ? Math.min(100, Math.round((res.ram_available_mb / 8192) * 100)) : 0
  const cpuPct = res ? Math.min(100, Math.round(res.cpu_load_pct)) : 0
  const bwPct = res ? Math.min(100, Math.round((res.bandwidth_kbps / 1200) * 100)) : 0
  const quotaPct = res ? Math.min(100, Math.round((res.api_quota_remaining / 500) * 100)) : 0

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight">Overview &amp; Telemetry</h1>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
            Live hardware health, routing distribution, cost savings, and Q&amp;A grounding metrics
          </p>
        </div>
        <button
          type="button"
          onClick={loadAll}
          className="inline-flex items-center gap-2 rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] px-3.5 py-2 text-xs font-medium hover:border-zinc-400 dark:hover:border-zinc-600 transition-colors"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin text-[#D97757]' : ''}`} />
          Refresh
        </button>
      </div>

      {err && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-700 dark:text-amber-300">
          {err}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <ServiceHealthCard title="PS1 Router Service (:8000)" icon={<Cpu className="h-4 w-4 text-[#D97757]" />} data={health.router} />
        <ServiceHealthCard title="PS7 Q&A + RAG Service (:8001)" icon={<Database className="h-4 w-4 text-emerald-500" />} data={health.qa} />
      </div>

      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Live Resource Snapshot
          </h2>
          {res && (
            <span className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-mono bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 text-zinc-700 dark:text-zinc-300">
              source: {res.source}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          <GaugeCard
            label="Free RAM"
            value={res ? `${res.ram_available_mb.toFixed(0)} MB` : '--'}
            sub={res && res.ram_available_mb < 1500 ? 'Below 1,500 MB floor · Local Paused' : 'Floor: 1,500 MB'}
            pct={ramPct}
            icon={<HardDrive className="h-4 w-4 text-zinc-500" />}
            danger={res ? res.ram_available_mb < 1500 : false}
          />
          <GaugeCard
            label="CPU Load"
            value={res ? `${res.cpu_load_pct.toFixed(1)}%` : '--'}
            sub={res && res.cpu_load_pct >= 90 ? 'At/above 90% ceiling · Local Paused' : 'Ceiling: 90%'}
            pct={cpuPct}
            icon={<Activity className="h-4 w-4 text-[#D97757]" />}
            danger={res ? res.cpu_load_pct >= 90 : false}
          />
          <GaugeCard
            label="Bandwidth"
            value={res ? `${res.bandwidth_kbps.toFixed(0)} kbps` : '--'}
            sub={res && res.bandwidth_kbps < 64 ? 'Below 64 kbps floor · Cloud Paused' : 'Cloud floor: 64 kbps'}
            pct={bwPct}
            icon={<Wifi className="h-4 w-4 text-emerald-500" />}
            danger={res ? res.bandwidth_kbps < 64 : false}
          />
          <GaugeCard
            label="Daily API Quota Left"
            value={res ? `${res.api_quota_remaining.toFixed(0)} / 500` : '--'}
            sub="Last 20% reserved for high"
            pct={quotaPct}
            icon={<Gauge className="h-4 w-4 text-amber-500" />}
            danger={res ? res.api_quota_remaining <= 100 : false}
          />
        </div>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard label="Routed Requests" value={String(routes.length)} sub={`${qas.length} Q&A queries logged`} icon={<Zap className="h-4 w-4 text-[#D97757]" />} />
        <KpiCard
          label="Cost Saved vs Cloud"
          value={`${stats.savedPct.toFixed(1)}%`}
          sub={`₹${stats.actualCost.toFixed(2)} actual vs ₹${stats.cloudCost.toFixed(2)}`}
          icon={<TrendingDown className="h-4 w-4 text-emerald-500" />}
          accent="emerald"
        />
        <KpiCard
          label="Latency p50 / p95"
          value={`${stats.p50} / ${stats.p95} ms`}
          sub={`Cache hit rate: ${stats.cacheRate.toFixed(1)}%`}
          icon={<Activity className="h-4 w-4 text-zinc-500" />}
        />
        <KpiCard
          label="Q&A Grounding"
          value={qas.length ? `${(stats.meanConf * 100).toFixed(0)}% conf` : '--'}
          sub={`Abstention rate: ${stats.abstainRate.toFixed(1)}%`}
          icon={<ShieldAlert className="h-4 w-4 text-zinc-500" />}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="surface-card rounded-2xl p-5">
          <h3 className="text-sm font-bold mb-4">Routing Mix</h3>
          {routes.length === 0 ? (
            <EmptyNote text="No routed traffic yet — send a prompt in Chat to see live bars." />
          ) : (
            <div className="space-y-3">
              {Object.entries(stats.routeCounts).map(([path, count]) => {
                const pct = Math.round((count / routes.length) * 100)
                const st = ROUTE_STYLES[path] || {
                  label: path,
                  badge: 'bg-zinc-500/10 text-zinc-500',
                  bar: 'bg-zinc-500',
                }
                return (
                  <div key={path} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-medium">{st.label}</span>
                      <span className="font-mono text-zinc-500 dark:text-zinc-400">
                        {count} ({pct}%)
                      </span>
                    </div>
                    <div className="h-2.5 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${pct}%` }}
                        transition={{ duration: 0.45 }}
                        className={`h-full rounded-full ${st.bar}`}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>

        <div className="surface-card rounded-2xl p-5 flex flex-col justify-between gap-4">
          <div>
            <h3 className="text-sm font-bold mb-3">Recent Request Latency (ms)</h3>
            {stats.recentLats.length === 0 ? (
              <EmptyNote text="Latency bars appear automatically after your first routed request." />
            ) : (
              <div className="h-28 flex items-end gap-1.5 pt-2">
                {stats.recentLats.map((ms, i) => {
                  const max = Math.max(...stats.recentLats, 100)
                  const h = Math.max(8, Math.round((ms / max) * 100))
                  return (
                    <motion.div
                      key={`${i}-${ms}`}
                      initial={{ height: 0 }}
                      animate={{ height: `${h}%` }}
                      transition={{ duration: 0.3 }}
                      title={`${ms} ms`}
                      className="flex-1 rounded-t bg-[#D97757] opacity-85 hover:opacity-100 min-w-[4px]"
                    />
                  )
                })}
              </div>
            )}
          </div>

          {qas.length > 0 && (
            <div className="pt-3 border-t border-zinc-200 dark:border-zinc-800">
              <div className="text-xs font-semibold text-zinc-500 dark:text-zinc-400 mb-2">
                Q&amp;A Intent Breakdown
              </div>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(stats.intentCounts).map(([intent, count]) => (
                  <span
                    key={intent}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black px-2.5 py-1 text-xs font-mono"
                  >
                    <span>{intent}</span>
                    <span className="font-bold text-[#D97757]">{count}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="surface-card rounded-2xl overflow-hidden">
        <div className="p-4 border-b border-zinc-200 dark:border-zinc-800 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold">Auditable Routing Decisions</h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Every decision quotes the exact hardware and quality numbers that chose it
            </p>
          </div>
          <div className="relative w-full sm:w-64">
            <Search className="h-3.5 w-3.5 text-zinc-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter query, route, reason..."
              className="w-full rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black pl-8 pr-3 py-1.5 text-xs outline-none focus:border-[#D97757]"
            />
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-zinc-100/70 dark:bg-zinc-950 text-zinc-500 dark:text-zinc-400 border-b border-zinc-200 dark:border-zinc-800">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Route</th>
                <th className="py-2.5 px-4 font-semibold">Query</th>
                <th className="py-2.5 px-4 font-semibold">Latency</th>
                <th className="py-2.5 px-4 font-semibold">Cost</th>
                <th className="py-2.5 px-4 font-semibold">Reasoning</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-200 dark:divide-zinc-800/70">
              {filteredRoutes.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-zinc-500 dark:text-zinc-400">
                    No matching routing decisions logged yet.
                  </td>
                </tr>
              ) : (
                filteredRoutes.map((r) => {
                  const st = ROUTE_STYLES[r.routed_to] || {
                    label: r.routed_to,
                    badge: 'bg-zinc-500/10 text-zinc-500 border-zinc-500/20',
                    bar: 'bg-zinc-500',
                  }
                  return (
                    <tr key={r.request_id} className="hover:bg-zinc-100/60 dark:hover:bg-zinc-900/60">
                      <td className="py-2.5 px-4 whitespace-nowrap">
                        <span className={`inline-flex items-center px-2 py-0.5 rounded-md border font-mono text-[11px] ${st.badge}`}>
                          {r.routed_to}
                        </span>
                      </td>
                      <td className="py-2.5 px-4 max-w-[220px] truncate font-medium" title={r.query}>
                        {r.query}
                      </td>
                      <td className="py-2.5 px-4 whitespace-nowrap font-mono">{r.latency_ms} ms</td>
                      <td className="py-2.5 px-4 whitespace-nowrap font-mono">
                        ₹{Number(r.estimated_cost || 0).toFixed(4)}
                      </td>
                      <td className="py-2.5 px-4 text-zinc-600 dark:text-zinc-300 max-w-lg whitespace-normal break-words leading-snug">
                        {r.reasoning}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

function ServiceHealthCard({
  title,
  icon,
  data,
}: {
  title: string
  icon: React.ReactNode
  data: HealthResponse | null
}) {
  const ok = data?.status === 'ok'
  return (
    <div className="surface-card rounded-2xl p-4 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 font-semibold text-sm">
          {icon}
          <span>{title}</span>
        </div>
        <span
          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
            ok
              ? 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
              : 'bg-amber-500/10 text-amber-600 dark:text-amber-400'
          }`}
        >
          {ok ? <CheckCircle2 className="h-3 w-3" /> : <AlertTriangle className="h-3 w-3" />}
          {data?.status || 'unreachable'}
        </span>
      </div>
      <div className="flex flex-wrap gap-1.5">
        {data
          ? Object.entries(data.components).map(([k, v]) => (
              <span
                key={k}
                className="rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black px-2 py-0.5 text-[11px] font-mono text-zinc-600 dark:text-zinc-300"
              >
                {k}: {Array.isArray(v) ? v.length : String(v)}
              </span>
            ))
          : <span className="text-xs text-zinc-500">Waiting for health response...</span>}
      </div>
    </div>
  )
}

function GaugeCard({
  label,
  value,
  sub,
  pct,
  icon,
  danger,
}: {
  label: string
  value: string
  sub: string
  pct: number
  icon: React.ReactNode
  danger: boolean
}) {
  return (
    <motion.div
      whileHover={{ y: -2 }}
      transition={{ duration: 0.16 }}
      className="surface-card rounded-2xl p-4 space-y-2.5"
    >
      <div className="flex items-center justify-between text-xs text-zinc-500 dark:text-zinc-400">
        <span className="font-medium">{label}</span>
        {icon}
      </div>
      <div className="text-xl font-bold tracking-tight font-mono">{value}</div>
      <div className="h-2 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
        <motion.div
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.45, ease: 'easeOut' }}
          className={`h-full rounded-full ${danger ? 'bg-rose-500' : 'bg-emerald-500'}`}
        />
      </div>
      <div className={`text-[11px] ${danger ? 'text-rose-500 font-medium' : 'text-zinc-500 dark:text-zinc-400'}`}>
        {sub}
      </div>
    </motion.div>
  )
}

function KpiCard({
  label,
  value,
  sub,
  icon,
  accent,
}: {
  label: string
  value: string
  sub: string
  icon: React.ReactNode
  accent?: 'emerald'
}) {
  return (
    <motion.div
      whileHover={{ y: -2 }}
      transition={{ duration: 0.16 }}
      className={`rounded-2xl border p-4 shadow-sm space-y-1.5 ${
        accent === 'emerald'
          ? 'border-emerald-500/30 bg-emerald-500/5 dark:bg-emerald-500/10'
          : 'surface-card'
      }`}
    >
      <div className="flex items-center justify-between text-xs text-zinc-500 dark:text-zinc-400">
        <span>{label}</span>
        {icon}
      </div>
      <div className="text-xl font-bold tracking-tight">{value}</div>
      <div className="text-[11px] text-zinc-500 dark:text-zinc-400">{sub}</div>
    </motion.div>
  )
}

function EmptyNote({ text }: { text: string }) {
  return (
    <div className="rounded-xl border border-dashed border-zinc-200 dark:border-zinc-800 py-8 px-4 text-center text-xs text-zinc-500 dark:text-zinc-400">
      <Cloud className="h-5 w-5 mx-auto mb-2 opacity-50" />
      {text}
    </div>
  )
}
