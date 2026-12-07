import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Lock, RefreshCw, ShieldAlert, ShieldCheck } from 'lucide-react'
import { extractApiError } from '../api/client'
import { getSecurityAudits } from '../api/monitoringApi'
import { getHealthReady } from '../api/systemApi'
import { useAuth } from '../context/AuthContext'
import StatCard from '../components/common/StatCard'
import StatusBadge from '../components/common/StatusBadge'
import {
  EmptyState,
  ErrorBanner,
  LoadingState,
  MissingApiNotice,
} from '../components/common/StateFeedback'

const BLOCKED_EVENTS = new Set([
  'AUTH_FAILURE',
  'AUTH_LOGIN_FAILURE',
  'AUTH_LOGIN_LOCKED',
  'AUTHZ_ADMIN_DENIED',
  'AUTHZ_CROSS_USER_DENIED',
  'AUTHZ_IMPERSONATION_ATTEMPT',
  'HITL_APPROVAL_BYPASS_ATTEMPT',
  'MCP_TOOL_DENIED',
  'MEMORY_CROSS_USER_DENIED',
  'REFRESH_TOKEN_REUSE_DETECTED',
])

export default function GuardrailsPage() {
  const { isAuthenticated, isAdmin } = useAuth()
  const [audits, setAudits] = useState([])
  const [readiness, setReadiness] = useState(null)
  const [eventFilter, setEventFilter] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadGuardrails = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const readyRes = await getHealthReady()
      setReadiness(readyRes)

      if (isAuthenticated && isAdmin) {
        const params = { limit: 100 }
        if (eventFilter.trim()) params.event_type = eventFilter.trim()
        const auditRes = await getSecurityAudits(params)
        setAudits(auditRes?.audits || [])
      } else {
        setAudits([])
      }
    } catch (err) {
      setError(extractApiError(err, 'Failed to fetch guardrail telemetry'))
    } finally {
      setLoading(false)
    }
  }, [isAuthenticated, isAdmin, eventFilter])

  useEffect(() => {
    loadGuardrails()
  }, [loadGuardrails])

  const blockedRows = audits.filter(
    (a) => BLOCKED_EVENTS.has(a.event_type) || a.outcome === 'DENIED' || a.outcome === 'FAILURE' || a.outcome === 'REVOKED'
  )

  return (
    <div className="space-y-6">
      <MissingApiNotice
        title="Input / Output Sanitization & Circuit Breaker Telemetry Endpoints Missing"
        endpointHint="GET /api/guardrails/status · GET /api/security/resilience"
        description="backend/services/security.py (analyze_prompt_injection, sanitize_model_output) and backend/services/reliability.py (CIRCUIT_BREAKERS, RATE_LIMITER) do not yet expose dedicated HTTP summary endpoints. Below renders only real data returned by GET /health/ready and Admin GET /api/security/audits."
      />

      {error && <ErrorBanner message={error} onRetry={loadGuardrails} />}
      {loading && <LoadingState label="Fetching security & guardrail audit events..." />}

      {!loading && (
        <div className="grid gap-4 sm:grid-cols-3">
          <StatCard
            title="Rate Limiter Health"
            value={readiness?.checks?.rate_limiter ? 'Operational' : 'Check Needed'}
            subtitle="From GET /health/ready"
            icon={ShieldCheck}
            accent={readiness?.checks?.rate_limiter ? 'emerald' : 'amber'}
          />
          <StatCard
            title="Recorded Security Audits"
            value={isAdmin ? audits.length : 'Admin Only'}
            subtitle="From GET /api/security/audits"
            icon={Lock}
            accent="purple"
          />
          <StatCard
            title="Blocked / Denied Events"
            value={isAdmin ? blockedRows.length : 'Admin Only'}
            subtitle="Auth failures, bypasses & RBAC blocks"
            icon={ShieldAlert}
            accent={blockedRows.length > 0 ? 'rose' : 'emerald'}
          />
        </div>
      )}

      {!loading && (!isAuthenticated || !isAdmin) && (
        <EmptyState
          icon={Lock}
          title="Admin session required for Security Audit Logs"
          description="GET /api/security/audits enforces _authenticate_admin_request(). Sign in with an Admin account to inspect blocked requests and security events."
          action={
            !isAuthenticated && (
              <Link to="/login" className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white">
                Sign In as Admin
              </Link>
            )
          }
        />
      )}

      {!loading && isAuthenticated && isAdmin && (
        <div className="glass-panel p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Backend Security Audit & Blocked Request Trail (`GET /api/security/audits`)
            </h3>
            <div className="flex items-center gap-2">
              <input
                type="text"
                value={eventFilter}
                onChange={(e) => setEventFilter(e.target.value)}
                placeholder="Filter event_type..."
                className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
              />
              <button
                type="button"
                onClick={loadGuardrails}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium dark:border-white/10"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh
              </button>
            </div>
          </div>

          {audits.length === 0 ? (
            <p className="text-xs text-slate-500 dark:text-slate-400">
              No security audit events recorded for the current filter.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 dark:border-white/10 dark:text-slate-400">
                    <th className="py-2 pr-3 font-medium">Timestamp</th>
                    <th className="py-2 pr-3 font-medium">Event</th>
                    <th className="py-2 pr-3 font-medium">Outcome</th>
                    <th className="py-2 pr-3 font-medium">Actor</th>
                    <th className="py-2 font-medium">Resource</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-white/[0.06]">
                  {audits.map((row, idx) => (
                    <tr key={row.audit_id || idx}>
                      <td className="py-2 pr-3 font-mono text-slate-500 dark:text-slate-400">
                        {String(row.created_at || '').slice(0, 19).replace('T', ' ')}
                      </td>
                      <td className="py-2 pr-3 font-mono font-medium text-slate-800 dark:text-slate-200">
                        {row.event_type}
                      </td>
                      <td className="py-2 pr-3">
                        <StatusBadge
                          label={row.outcome}
                          tone={
                            row.outcome === 'SUCCESS'
                              ? 'success'
                              : row.outcome === 'DENIED' || row.outcome === 'FAILURE' || row.outcome === 'REVOKED'
                                ? 'error'
                                : 'neutral'
                          }
                        />
                      </td>
                      <td className="py-2 pr-3 text-slate-600 dark:text-slate-300">
                        {row.actor_user_id || 'anonymous'}
                      </td>
                      <td className="py-2 font-mono text-slate-500 dark:text-slate-400">
                        {row.resource_type || '-'}:{row.resource_id || '-'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
