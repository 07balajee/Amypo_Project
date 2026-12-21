export type Role = 'student' | 'staff'

export interface AuthUser {
  user_id: string
  role: Role
  student_id?: string | null
  token: string
}

export interface HealthResponse {
  status: 'ok' | 'degraded' | 'down'
  components: Record<string, unknown>
  version: string
}

export interface ResourceStatus {
  ram_available_mb: number
  cpu_load_pct: number
  bandwidth_kbps: number
  api_quota_remaining: number
  source: 'live' | 'scenario' | 'manual'
  sampled_at: string
}

export interface RouteLogRow {
  request_id: string
  ts: string
  query: string
  routed_to: 'local_model' | 'cloud_api' | 'cache' | 'offline_fallback' | string
  reasoning: string
  latency_ms: number
  estimated_cost: number
  tokens_in?: number | null
  tokens_out?: number | null
  cache_level?: string | null
  replanned?: number | boolean
}

export interface QaLogRow {
  id: number
  ts: string
  user_id?: string | null
  conversation_id?: string | null
  question: string
  intent?: string | null
  path?: string | null
  confidence?: number | null
  abstained?: number | boolean
}

export interface TelemetryResponse {
  routes: RouteLogRow[]
  qas: QaLogRow[]
}

export interface SourceItem {
  record_id: string
  snippet: string
}

export interface ChatResponse {
  mode: 'qa' | 'router'
  answer: string
  user_id: string
  role: Role
  sources: SourceItem[]
  confidence?: number | null
  routed_to?: string | null
  reasoning?: string | null
  latency_ms: number
  estimated_cost: number
  meta: Record<string, unknown>
}

export interface SimulatePayload {
  mode: 'scenario' | 'manual' | 'live'
  scenario_file?: string
  t_sec?: number
  ram_available_mb?: number
  cpu_load_pct?: number
  bandwidth_kbps?: number
  api_quota_remaining?: number
}
