import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Ban,
  CheckCircle2,
  CheckSquare,
  History,
  RefreshCw,
  ShieldAlert,
  XCircle,
} from 'lucide-react'
import toast from 'react-hot-toast'
import { getApprovalDetail, listApprovals, submitApprovalDecision } from '../api/approvalsApi'
import { extractApiError } from '../api/client'
import { useAuth } from '../context/AuthContext'
import { useSettings } from '../context/SettingsContext'
import StatusBadge from '../components/common/StatusBadge'
import { EmptyState, ErrorBanner, LoadingState } from '../components/common/StateFeedback'

export default function ApprovalCenterPage() {
  const { isAuthenticated, refreshPendingCount } = useAuth()
  const { selectedModel } = useSettings()
  const [approvals, setApprovals] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [statusFilter, setStatusFilter] = useState('ALL')
  const [riskFilter, setRiskFilter] = useState('ALL')
  const [search, setSearch] = useState('')
  const [reasons, setReasons] = useState({})
  const [highConfirmed, setHighConfirmed] = useState({})
  const [busyId, setBusyId] = useState('')
  const [auditsById, setAuditsById] = useState({})

  const fetchApprovals = useCallback(async () => {
    if (!isAuthenticated) {
      setLoading(false)
      return
    }
    setLoading(true)
    setError('')
    try {
      const params = {}
      if (statusFilter !== 'ALL') params.status = statusFilter
      if (riskFilter !== 'ALL') params.risk_level = riskFilter
      if (search.trim()) params.q = search.trim()
      const res = await listApprovals(params)
      setApprovals(res?.approvals || [])
      await refreshPendingCount()
    } catch (err) {
      setError(extractApiError(err, 'Failed to load HITL approvals'))
    } finally {
      setLoading(false)
    }
  }, [isAuthenticated, statusFilter, riskFilter, search, refreshPendingCount])

  useEffect(() => {
    fetchApprovals()
  }, [fetchApprovals])

  const handleDecision = async (approvalId, action) => {
    setBusyId(approvalId)
    try {
      const target = approvals.find((a) => a.approval_id === approvalId)
      const res = await submitApprovalDecision(approvalId, action, {
        reason: reasons[approvalId] || '',
        autoResume: true,
        modelName: selectedModel,
        resumeToken: target?.resume_token || '',
      })
      toast.success(`Request ${res?.approval?.status || action}`)
      await fetchApprovals()
    } catch (err) {
      toast.error(extractApiError(err, 'Could not submit decision'))
    } finally {
      setBusyId('')
    }
  }

  const toggleAudit = async (approvalId) => {
    if (auditsById[approvalId]) {
      setAuditsById((prev) => {
        const next = { ...prev }
        delete next[approvalId]
        return next
      })
      return
    }
    try {
      const res = await getApprovalDetail(approvalId)
      setAuditsById((prev) => ({ ...prev, [approvalId]: res?.audit_history || [] }))
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to load audit trail'))
    }
  }

  if (!isAuthenticated) {
    return (
      <EmptyState
        icon={ShieldAlert}
        title="Sign in required for Approval Center"
        description="HITL approval requests are strictly scoped to the authenticated user via GET /api/approvals."
        action={
          <Link to="/login" className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white">
            Sign In
          </Link>
        }
      />
    )
  }

  return (
    <div className="space-y-5">
      {/* Filter Bar */}
      <div className="glass-panel flex flex-wrap items-center gap-3 p-4">
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search tool, agent, or arguments..."
          className="min-w-[200px] flex-1 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
        />
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
        >
          {['ALL', 'PENDING', 'APPROVED', 'REJECTED', 'EXECUTED', 'FAILED', 'CANCELLED', 'EXPIRED'].map(
            (st) => (
              <option key={st} value={st}>
                Status: {st}
              </option>
            )
          )}
        </select>
        <select
          value={riskFilter}
          onChange={(e) => setRiskFilter(e.target.value)}
          className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
        >
          {['ALL', 'HIGH', 'MEDIUM', 'LOW'].map((rk) => (
            <option key={rk} value={rk}>
              Risk: {rk}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={fetchApprovals}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-2 text-xs font-medium hover:border-purple-500/40 dark:border-white/10"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Refresh
        </button>
      </div>

      {error && <ErrorBanner message={error} onRetry={fetchApprovals} />}
      {loading && <LoadingState label="Loading HITL approvals..." />}

      {!loading && approvals.length === 0 && (
        <EmptyState
          icon={CheckSquare}
          title="No approval requests match filters"
          description="When a MEDIUM or HIGH risk MCP or agent action pauses for human approval, its card appears here."
        />
      )}

      {/* Approval Cards */}
      <div className="space-y-4">
        {approvals.map((app) => {
          const id = app.approval_id
          const isPending = app.status === 'PENDING'
          const isHigh = String(app.risk_level).toUpperCase() === 'HIGH'
          const approveAllowed = !isHigh || Boolean(highConfirmed[id])

          return (
            <div key={id} className="glass-panel p-5">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-sm font-semibold text-slate-900 dark:text-white">
                      {app.tool_name}
                    </span>
                    <span className="font-mono text-xs text-slate-400">
                      ({app.server_id || 'builtin'} · {app.agent_name})
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                    {app.action_description}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge label={`${app.risk_level} RISK`} tone={app.risk_level} />
                  <StatusBadge label={app.status} tone={app.status} dot />
                </div>
              </div>

              {app.why_required && (
                <p className="mt-2.5 rounded-xl border border-purple-500/20 bg-purple-500/5 px-3 py-2 text-xs text-slate-700 dark:text-slate-300">
                  {app.why_required}
                </p>
              )}

              <pre className="mt-3 max-h-48 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-xs text-purple-100">
                {JSON.stringify(app.tool_arguments || {}, null, 2)}
              </pre>

              {isPending && (
                <div className="mt-4 space-y-3 border-t border-slate-200/80 pt-3 dark:border-white/10">
                  <input
                    type="text"
                    value={reasons[id] || ''}
                    onChange={(e) => setReasons((p) => ({ ...p, [id]: e.target.value }))}
                    placeholder="Optional decision note / audit reason..."
                    className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                  />
                  {isHigh && (
                    <label className="flex items-center gap-2 text-xs text-amber-700 dark:text-amber-300">
                      <input
                        type="checkbox"
                        checked={Boolean(highConfirmed[id])}
                        onChange={(e) =>
                          setHighConfirmed((p) => ({ ...p, [id]: e.target.checked }))
                        }
                      />
                      I confirm I have reviewed this HIGH RISK action and accept executing it.
                    </label>
                  )}
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      disabled={busyId === id || !approveAllowed}
                      onClick={() => handleDecision(id, 'approve')}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-45"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" /> Approve & Resume
                    </button>
                    <button
                      type="button"
                      disabled={busyId === id}
                      onClick={() => handleDecision(id, 'reject')}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-45"
                    >
                      <XCircle className="h-3.5 w-3.5" /> Reject
                    </button>
                    <button
                      type="button"
                      disabled={busyId === id}
                      onClick={() => handleDecision(id, 'cancel')}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 px-3.5 py-2 text-xs font-medium dark:border-white/15"
                    >
                      <Ban className="h-3.5 w-3.5" /> Cancel
                    </button>
                  </div>
                </div>
              )}

              {app.execution_result && (
                <p className="mt-3 text-xs text-slate-600 dark:text-slate-300">
                  <strong>Execution Result:</strong> {app.execution_result}
                </p>
              )}

              <div className="mt-3 flex items-center justify-between border-t border-slate-200/70 pt-2.5 text-[11px] text-slate-500 dark:border-white/[0.06] dark:text-slate-400">
                <span>
                  ID: <code className="font-mono">{id.slice(0, 12)}…</code> · Created:{' '}
                  {String(app.created_at || '').slice(0, 19).replace('T', ' ')}
                </span>
                <button
                  type="button"
                  onClick={() => toggleAudit(id)}
                  className="inline-flex items-center gap-1 font-medium text-purple-600 hover:underline dark:text-purple-400"
                >
                  <History className="h-3.5 w-3.5" />
                  {auditsById[id] ? 'Hide Audit Trail' : 'Audit Trail'}
                </button>
              </div>

              {auditsById[id] && (
                <div className="mt-2 space-y-1 rounded-xl border border-slate-200/70 bg-slate-50/80 p-3 text-[11px] dark:border-white/10 dark:bg-white/[0.02]">
                  {auditsById[id].map((ev, idx) => (
                    <div key={idx} className="flex flex-wrap gap-2">
                      <span className="font-mono text-slate-400">
                        {String(ev.created_at || '').slice(0, 19).replace('T', ' ')}
                      </span>
                      <span className="font-semibold text-slate-800 dark:text-slate-200">
                        {ev.event_type}
                      </span>
                      <span className="text-slate-600 dark:text-slate-400">{ev.details}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
