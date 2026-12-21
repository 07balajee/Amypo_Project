import { useState } from 'react'
import { motion } from 'framer-motion'
import {
  Activity,
  FileSpreadsheet,
  Flame,
  Play,
  RotateCcw,
  SlidersHorizontal,
} from 'lucide-react'
import { updateSimulator } from '../api'

interface Props {
  token: string
}

const SCENARIO_TRACES = [
  { id: 'steady', label: 'steady.csv', desc: 'Nominal RAM, CPU, and network capacity' },
  { id: 'ram_squeeze', label: 'ram_squeeze.csv', desc: 'Time-series memory & network pressure trace' },
  { id: 'bandwidth_drop', label: 'bandwidth_drop.csv', desc: 'Gradual uplink degradation trace' },
  { id: 'flapping', label: 'flapping.csv', desc: 'Oscillating link around threshold boundary' },
  { id: 'quota_exhaustion', label: 'quota_exhaustion.csv', desc: 'Remote quota depletion & reserve trace' },
  { id: 'remote_down', label: 'remote_down.csv', desc: 'Remote tier outage & recovery trace' },
]

export function SimulatorPage({ token }: Props) {
  const [simMode, setSimMode] = useState<'scenario' | 'manual' | 'live'>('scenario')
  const [scenarioFile, setScenarioFile] = useState('steady')
  const [holdTime, setHoldTime] = useState(false)
  const [tSec, setTSec] = useState(100)

  const [ram, setRam] = useState(3000)
  const [cpu, setCpu] = useState(30)
  const [bw, setBw] = useState(900)
  const [quota, setQuota] = useState(480)

  const [busy, setBusy] = useState(false)
  const [lastSnap, setLastSnap] = useState<Record<string, unknown> | null>(null)
  const [banner, setBanner] = useState<string | null>(null)

  async function applyConfig(label: string, payload: Parameters<typeof updateSimulator>[1]) {
    setBusy(true)
    setBanner(null)
    try {
      const res = await updateSimulator(token, payload)
      setLastSnap(res.snapshot)
      setBanner(`Updated simulator to "${label}" (source: ${res.mode})`)
    } catch (err) {
      setBanner(err instanceof Error ? err.message : 'Simulator update failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight">Resource Simulator</h1>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
            Configure resource monitor mode: replay time-series traces, override individual metrics, or sample live OS telemetry
          </p>
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => {
            setSimMode('live')
            applyConfig('Live OS Sensors', { mode: 'live' })
          }}
          className="inline-flex items-center gap-2 rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] px-3.5 py-2 text-xs font-medium hover:border-zinc-400 dark:hover:border-zinc-600 transition-colors"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset to Live Sensors
        </button>
      </div>

      {banner && (
        <motion.div
          initial={{ opacity: 0, y: -6 }}
          animate={{ opacity: 1, y: 0 }}
          className="rounded-xl border border-[#D97757]/40 bg-[#D97757]/10 px-4 py-2.5 text-xs font-medium text-[#D97757]"
        >
          {banner}
        </motion.div>
      )}

      {/* Mode Switcher */}
      <div className="inline-flex rounded-full border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-[#0D0D0F] p-1">
        {(
          [
            { id: 'scenario', label: 'Scenario Trace', icon: <FileSpreadsheet className="h-3.5 w-3.5" /> },
            { id: 'manual', label: 'Manual Override', icon: <SlidersHorizontal className="h-3.5 w-3.5" /> },
            { id: 'live', label: 'Live OS Mode', icon: <Activity className="h-3.5 w-3.5" /> },
          ] as const
        ).map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => setSimMode(m.id)}
            className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-xs font-semibold transition-all ${
              simMode === m.id
                ? 'bg-zinc-900 dark:bg-white text-white dark:text-black shadow-sm'
                : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white'
            }`}
          >
            {m.icon}
            <span>{m.label}</span>
          </button>
        ))}
      </div>

      {/* Controls + Active Snapshot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 surface-card rounded-2xl p-5 space-y-5">
          {simMode === 'scenario' && (
            <>
              <div className="flex items-center gap-2 font-bold text-sm">
                <FileSpreadsheet className="h-4 w-4 text-[#D97757]" />
                Time-Series Scenario Trace
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {SCENARIO_TRACES.map((tr) => {
                  const selected = scenarioFile === tr.id
                  return (
                    <button
                      key={tr.id}
                      type="button"
                      onClick={() => setScenarioFile(tr.id)}
                      className={`text-left rounded-xl border p-3 transition-all ${
                        selected
                          ? 'border-[#D97757] bg-[#D97757]/10'
                          : 'border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black hover:border-zinc-400 dark:hover:border-zinc-600'
                      }`}
                    >
                      <div className="text-xs font-mono font-bold">{tr.label}</div>
                      <div className="text-[11px] text-zinc-500 dark:text-zinc-400 mt-0.5">
                        {tr.desc}
                      </div>
                    </button>
                  )
                })}
              </div>

              <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black p-3.5 space-y-3">
                <label className="flex items-center gap-2 text-xs font-medium cursor-pointer">
                  <input
                    type="checkbox"
                    checked={holdTime}
                    onChange={(e) => setHoldTime(e.target.checked)}
                    className="rounded accent-[#D97757]"
                  />
                  <span>Hold trace at a fixed timestamp (t_sec)</span>
                </label>

                {holdTime && (
                  <SliderField
                    label="Timestamp (seconds)"
                    min={0}
                    max={300}
                    step={5}
                    value={tSec}
                    onChange={setTSec}
                    warn={false}
                  />
                )}
              </div>

              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  applyConfig(
                    holdTime ? `${scenarioFile} @ ${tSec}s` : `${scenarioFile} (playback)`,
                    {
                      mode: 'scenario',
                      scenario_file: scenarioFile,
                      ...(holdTime ? { t_sec: tSec } : {}),
                    },
                  )
                }
                className="inline-flex items-center gap-2 rounded-full bg-[#D97757] hover:bg-[#c86646] text-white text-xs font-semibold px-5 py-2.5 transition-colors"
              >
                <Play className="h-3.5 w-3.5" />
                Apply Scenario Trace
              </button>
            </>
          )}

          {simMode === 'manual' && (
            <>
              <div className="flex items-center gap-2 font-bold text-sm">
                <SlidersHorizontal className="h-4 w-4 text-[#D97757]" />
                Manual Metric Overrides
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <SliderField label="Free RAM (MB)" min={256} max={8192} step={64} value={ram} onChange={setRam} warn={ram < 1500} />
                <SliderField label="CPU Load (%)" min={0} max={100} step={1} value={cpu} onChange={setCpu} warn={cpu >= 90} />
                <SliderField label="Bandwidth (kbps)" min={0} max={2000} step={16} value={bw} onChange={setBw} warn={bw < 64} />
                <SliderField label="API Quota Left" min={0} max={500} step={10} value={quota} onChange={setQuota} warn={quota < 100} />
              </div>

              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  applyConfig('Manual Override', {
                    mode: 'manual',
                    ram_available_mb: ram,
                    cpu_load_pct: cpu,
                    bandwidth_kbps: bw,
                    api_quota_remaining: quota,
                  })
                }
                className="inline-flex items-center gap-2 rounded-full bg-[#D97757] hover:bg-[#c86646] text-white text-xs font-semibold px-5 py-2.5 transition-colors"
              >
                <Flame className="h-3.5 w-3.5" />
                Apply Manual Override
              </button>
            </>
          )}

          {simMode === 'live' && (
            <div className="space-y-4">
              <div className="flex items-center gap-2 font-bold text-sm">
                <Activity className="h-4 w-4 text-emerald-500" />
                Live Host Telemetry
              </div>
              <p className="text-xs text-zinc-600 dark:text-zinc-300 leading-relaxed">
                Clears all scenario traces and manual overrides so the router reads real-time RAM
                and CPU usage directly from the host OS via <span className="font-mono">psutil</span>,
                plus live <span className="font-mono">llama.cpp</span> queue depth and MySQL quota.
              </p>
              <button
                type="button"
                disabled={busy}
                onClick={() => applyConfig('Live OS Sensors', { mode: 'live' })}
                className="inline-flex items-center gap-2 rounded-full bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold px-5 py-2.5 transition-colors"
              >
                <Activity className="h-3.5 w-3.5" />
                Switch to Live Mode
              </button>
            </div>
          )}
        </div>

        <div className="lg:col-span-5 surface-card rounded-2xl p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-bold mb-2">Active Snapshot State</h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mb-3">
              Exact snapshot metrics read by <span className="font-mono">decide()</span>:
            </p>
            <pre className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-black p-3.5 text-[11px] font-mono overflow-x-auto max-h-64">
              {lastSnap ? JSON.stringify(lastSnap, null, 2) : 'Apply a simulator configuration to inspect the active snapshot.'}
            </pre>
          </div>
        </div>
      </div>
    </div>
  )
}

function SliderField({
  label,
  min,
  max,
  step,
  value,
  onChange,
  warn,
}: {
  label: string
  min: number
  max: number
  step: number
  value: number
  onChange: (n: number) => void
  warn: boolean
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex justify-between text-xs">
        <span className="font-medium text-zinc-700 dark:text-zinc-300">{label}</span>
        <span className={`font-mono font-bold ${warn ? 'text-rose-500' : 'text-[#D97757]'}`}>
          {value}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-[#D97757] cursor-pointer"
      />
    </div>
  )
}
