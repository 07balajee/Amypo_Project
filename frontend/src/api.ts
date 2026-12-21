import type {
  AuthUser,
  ChatResponse,
  HealthResponse,
  ResourceStatus,
  SimulatePayload,
  TelemetryResponse,
} from './types'

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const data = await res.json()
      if (data?.detail) detail = String(data.detail)
    } catch {
      // ignore JSON parse error
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

function authHeaders(token: string): Record<string, string> {
  return {
    Authorization: `Bearer ${token}`,
    'Content-Type': 'application/json',
  }
}

export async function login(user_id: string, passcode: string): Promise<AuthUser> {
  const data = await req<{
    access_token: string
    user_id: string
    role: 'student' | 'staff'
    student_id?: string | null
  }>('/qa-api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_id: user_id.trim(), passcode }),
  })
  return {
    user_id: data.user_id,
    role: data.role,
    student_id: data.student_id,
    token: data.access_token,
  }
}

export async function fetchMe(token: string): Promise<{ user_id: string; role: 'student' | 'staff' }> {
  return req('/qa-api/auth/me', { headers: { Authorization: `Bearer ${token}` } })
}

export async function fetchHealth(): Promise<{
  router: HealthResponse | null
  qa: HealthResponse | null
}> {
  const [r, q] = await Promise.allSettled([
    req<HealthResponse>('/router-api/health'),
    req<HealthResponse>('/qa-api/health'),
  ])
  return {
    router: r.status === 'fulfilled' ? r.value : null,
    qa: q.status === 'fulfilled' ? q.value : null,
  }
}

export async function fetchResourceStatus(): Promise<ResourceStatus> {
  return req<ResourceStatus>('/router-api/resource-status')
}

export async function fetchTelemetry(token: string, limit = 200): Promise<TelemetryResponse> {
  return req<TelemetryResponse>(`/router-api/admin/telemetry?limit=${limit}`, {
    headers: { Authorization: `Bearer ${token}` },
  })
}

export async function updateSimulator(
  token: string,
  payload: SimulatePayload,
): Promise<{ ok: boolean; mode: string; snapshot: Record<string, unknown> }> {
  return req('/router-api/admin/simulate', {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify(payload),
  })
}

export async function sendChat(
  token: string,
  body: {
    message: string
    mode: 'qa' | 'router'
    complexity_hint?: 'low' | 'medium' | 'high' | null
    conversation_id: string
  },
): Promise<ChatResponse> {
  return req<ChatResponse>('/qa-api/chat', {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify(body),
  })
}

export async function streamChat(
  token: string,
  body: {
    message: string
    mode: 'qa' | 'router'
    complexity_hint?: 'low' | 'medium' | 'high' | null
    conversation_id: string
  },
  onDelta: (delta: string) => void,
): Promise<ChatResponse> {
  const res = await fetch('/qa-api/chat/stream', {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) {
    throw new Error(`Stream error: ${res.status} ${res.statusText}`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finalResp: ChatResponse | null = null

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() || ''

    for (const chunk of parts) {
      for (const line of chunk.split('\n')) {
        if (!line.startsWith('data:')) continue
        const raw = line.slice(5).trim()
        if (!raw) continue
        const evt = JSON.parse(raw)
        if (evt.error) throw new Error(String(evt.error))
        if (evt.delta) onDelta(String(evt.delta))
        if (evt.done) finalResp = evt as ChatResponse
      }
    }
  }

  if (!finalResp) {
    throw new Error('Stream ended without final payload')
  }
  return finalResp
}

/** Counterfactual always-cloud INR cost matching data/synthetic/pricing.yaml */
export function alwaysCloudPriceInr(tokensIn?: number | null, tokensOut?: number | null): number {
  const tin = tokensIn && tokensIn > 0 ? tokensIn : 20
  const tout = tokensOut && tokensOut > 0 ? tokensOut : 128
  const metered = (tin / 1000) * 0.25 + (tout / 1000) * 1.0
  return Math.max(0.02, metered)
}
