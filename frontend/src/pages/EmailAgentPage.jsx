import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { CheckCircle2, Mail, RefreshCw, Send, ShieldAlert, XCircle } from 'lucide-react'
import toast from 'react-hot-toast'
import { sendChatMessage } from '../api/chatApi'
import { listApprovals, cacheApprovalToken, submitApprovalDecision } from '../api/approvalsApi'
import { extractApiError } from '../api/client'
import { executeMcpTool, listMcpTools } from '../api/mcpApi'
import { useAuth } from '../context/AuthContext'
import { useSettings } from '../context/SettingsContext'
import StatusBadge from '../components/common/StatusBadge'
import { EmptyState, ErrorBanner, LoadingState } from '../components/common/StateFeedback'

export default function EmailAgentPage() {
  const { isAuthenticated, refreshPendingCount } = useAuth()
  const { selectedModel } = useSettings()
  const [loadingCfg, setLoadingCfg] = useState(true)
  const [emailTools, setEmailTools] = useState([])
  const [cfgStatus, setCfgStatus] = useState(null)
  const [cfgError, setCfgError] = useState('')

  const [to, setTo] = useState('')
  const [cc, setCc] = useState('')
  const [subject, setSubject] = useState('')
  const [body, setBody] = useState('')
  const [approvalIdInput, setApprovalIdInput] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [execState, setExecState] = useState(null)
  const [pendingApproval, setPendingApproval] = useState(null)

  const EMAIL_THREAD = 'email-agent-ui'

  const loadEmailState = useCallback(async () => {
    if (!isAuthenticated) {
      setLoadingCfg(false)
      return
    }
    setLoadingCfg(true)
    setCfgError('')
    try {
      const [toolsRes, appRes] = await Promise.all([
        listMcpTools(),
        listApprovals({ status: 'PENDING', thread_id: EMAIL_THREAD }),
      ])
      const found = (toolsRes?.tools || []).filter(
        (t) =>
          t.registered_name.includes('email') ||
          t.server_id === 'email_mcp'
      )
      setEmailTools(found)
      setPendingApproval((appRes?.approvals || [])[0] || null)

      const hasCheck = found.some((t) => t.registered_name === 'check_email_configuration')
      if (hasCheck) {
        const res = await executeMcpTool({ toolName: 'check_email_configuration', args: {} })
        if (res?.output) {
          setCfgStatus(JSON.parse(res.output))
        }
      } else {
        setCfgStatus(null)
      }
    } catch (err) {
      setCfgError(extractApiError(err, 'Could not inspect email MCP configuration'))
    } finally {
      setLoadingCfg(false)
    }
  }, [isAuthenticated])

  useEffect(() => {
    loadEmailState()
  }, [loadEmailState])

  const handlePrepareWithHitl = async (e) => {
    e.preventDefault()
    if (!to.trim() || !subject.trim() || !body.trim()) {
      toast.error('Recipient, subject, and body are required')
      return
    }
    setSubmitting(true)
    setExecState(null)
    try {
      const prompt = [
        `Send an email to ${to.trim()}`,
        cc.trim() ? `CC: ${cc.trim()}` : '',
        `with subject "${subject.trim()}"`,
        `and body: ${body.trim()}`,
      ]
        .filter(Boolean)
        .join(' ')

      const res = await sendChatMessage({
        message: prompt,
        threadId: EMAIL_THREAD,
        modelName: selectedModel,
        memoryEnabled: false,
      })
      setExecState(res)
      if (res?.approval_required && res?.pending_approval) {
        cacheApprovalToken(res.pending_approval)
        setPendingApproval(res.pending_approval)
        await refreshPendingCount()
        toast('Email staged for HITL approval', { icon: '🛡️' })
      } else {
        const appRes = await listApprovals({ status: 'PENDING', thread_id: EMAIL_THREAD })
        const first = (appRes?.approvals || [])[0] || null
        if (first) {
          setPendingApproval(first)
          await refreshPendingCount()
          toast('Email staged for HITL approval', { icon: '🛡️' })
        }
      }
    } catch (err) {
      const msg = extractApiError(err, 'Failed to stage email')
      setExecState({ status: 'Failed', error: msg })
      toast.error(msg)
    } finally {
      setSubmitting(false)
    }
  }

  const handleDirectWithApprovalId = async () => {
    if (!approvalIdInput.trim()) {
      toast.error('Enter a verified approval_id first')
      return
    }
    setSubmitting(true)
    try {
      const res = await executeMcpTool({
        toolName: 'send_email',
        args: { to: to.trim(), subject: subject.trim(), body: body.trim(), cc: cc.trim() },
        approvalId: approvalIdInput.trim(),
      })
      setExecState(res)
      toast.success('Executed send_email via /mcp/tools/execute')
    } catch (err) {
      const msg = extractApiError(err, 'send_email failed')
      setExecState(err?.response?.data || { status: 'error', error: msg })
      toast.error(msg)
    } finally {
      setSubmitting(false)
    }
  }

  const handleDecision = async (action) => {
    if (!pendingApproval) return
    try {
      const res = await submitApprovalDecision(pendingApproval.approval_id, action, {
        autoResume: true,
        modelName: selectedModel,
        resumeToken: pendingApproval?.resume_token || '',
      })
      setPendingApproval(null)
      setExecState(res)
      await refreshPendingCount()
      toast.success(`Email action ${res?.approval?.status || action}`)
    } catch (err) {
      toast.error(extractApiError(err, 'Approval decision failed'))
    }
  }

  if (!isAuthenticated) {
    return (
      <EmptyState
        icon={ShieldAlert}
        title="Sign in required for Email Agent"
        description="Authenticate to inspect email_mcp configuration and stage HIGH-RISK email HITL approvals."
        action={
          <Link to="/login" className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white">
            Sign In
          </Link>
        }
      />
    )
  }

  return (
    <div className="space-y-6">
      {cfgError && <ErrorBanner message={cfgError} onRetry={loadEmailState} />}
      {loadingCfg && <LoadingState label="Checking email_mcp server status..." />}

      {!loadingCfg && (
        <div className="grid gap-6 lg:grid-cols-[1fr_1.3fr]">
          {/* Configuration Panel */}
          <div className="glass-panel p-5">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
                <Mail className="h-4 w-4 text-purple-500" />
                Email MCP Configuration
              </h3>
              <button
                type="button"
                onClick={loadEmailState}
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-white/5"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            </div>

            {emailTools.length === 0 ? (
              <p className="text-xs text-rose-500">
                No email MCP tools detected from `/mcp/tools`. Check `mcp_servers.json` (`email_mcp`).
              </p>
            ) : (
              <div className="space-y-3 text-xs">
                <div className="flex flex-wrap gap-2">
                  {emailTools.map((t) => (
                    <StatusBadge
                      key={t.registered_name}
                      label={`${t.registered_name} (${t.permission})`}
                      tone={t.permission === 'require_approval' ? 'high' : 'allow'}
                    />
                  ))}
                </div>

                {cfgStatus && (
                  <div className="space-y-2 rounded-xl border border-slate-200/80 bg-slate-50/80 p-3.5 dark:border-white/[0.08] dark:bg-white/[0.02]">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500 dark:text-slate-400">SMTP Ready</span>
                      <StatusBadge
                        label={cfgStatus.ready_to_send ? 'Configured' : 'Missing .env Credentials'}
                        tone={cfgStatus.ready_to_send ? 'success' : 'warning'}
                        dot
                      />
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500 dark:text-slate-400">SMTP Host</span>
                      <span className="font-mono">{cfgStatus.smtp_host || '—'}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500 dark:text-slate-400">Port</span>
                      <span className="font-mono">{cfgStatus.smtp_port}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500 dark:text-slate-400">Sender (From)</span>
                      <span className="font-mono">{cfgStatus.smtp_from || 'Not set'}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500 dark:text-slate-400">TEST_EMAIL_RECIPIENT</span>
                      <StatusBadge
                        label={cfgStatus.test_email_recipient_configured ? 'Configured' : 'Unset'}
                        tone={cfgStatus.test_email_recipient_configured ? 'success' : 'neutral'}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Send Email Form */}
          <div className="glass-panel p-5">
            <h3 className="mb-1 text-sm font-semibold text-slate-900 dark:text-white">
              Compose & Dispatch Email (HITL Protected)
            </h3>
            <p className="mb-4 text-xs text-slate-500 dark:text-slate-400">
              `send_email` is classified <strong>HIGH RISK</strong>. Staging pauses for explicit HITL approval before SMTP execution.
            </p>

            <form onSubmit={handlePrepareWithHitl} className="space-y-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Recipient (To)
                  </label>
                  <input
                    type="email"
                    required
                    value={to}
                    onChange={(e) => setTo(e.target.value)}
                    placeholder="recipient@example.com"
                    className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                    CC (optional)
                  </label>
                  <input
                    type="email"
                    value={cc}
                    onChange={(e) => setCc(e.target.value)}
                    placeholder="cc@example.com"
                    className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                  />
                </div>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Subject
                </label>
                <input
                  type="text"
                  required
                  value={subject}
                  onChange={(e) => setSubject(e.target.value)}
                  placeholder="Project Update"
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Message Body
                </label>
                <textarea
                  rows={4}
                  required
                  value={body}
                  onChange={(e) => setBody(e.target.value)}
                  placeholder="Write your email message..."
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                />
              </div>

              <div className="flex flex-wrap items-center gap-2.5 pt-1">
                <button
                  type="submit"
                  disabled={submitting}
                  className="gradient-pill inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white shadow-glow disabled:opacity-50"
                >
                  <Send className="h-3.5 w-3.5" />
                  {submitting ? 'Staging...' : 'Stage Email for HITL Approval'}
                </button>
              </div>
            </form>

            {/* Direct /mcp/tools/execute with Approval ID */}
            <div className="mt-4 border-t border-slate-200 pt-4 dark:border-white/10">
              <p className="mb-2 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                Or execute directly with a pre-approved HITL `approval_id` (`/mcp/tools/execute`):
              </p>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={approvalIdInput}
                  onChange={(e) => setApprovalIdInput(e.target.value)}
                  placeholder="approval_id UUID"
                  className="flex-1 rounded-xl border border-slate-200 bg-white px-3 py-1.5 font-mono text-xs dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                />
                <button
                  type="button"
                  disabled={submitting}
                  onClick={handleDirectWithApprovalId}
                  className="rounded-xl border border-slate-300 px-3 py-1.5 text-xs font-medium hover:border-purple-500/40 dark:border-white/15"
                >
                  Execute Approved
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Pending HITL Card */}
      {pendingApproval && (
        <div className="glass-panel border-amber-500/40 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="flex items-center gap-2 text-sm font-semibold text-amber-600 dark:text-amber-300">
              <ShieldAlert className="h-4 w-4" />
              HITL Approval Required Before Sending Email
            </h4>
            <StatusBadge label="HIGH RISK · PENDING" tone="high" />
          </div>
          <pre className="mt-3 overflow-x-auto rounded-xl bg-slate-950 p-3 font-mono text-xs text-purple-100">
            {JSON.stringify(pendingApproval.tool_arguments || {}, null, 2)}
          </pre>
          <div className="mt-3 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => handleDecision('approve')}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
            >
              <CheckCircle2 className="h-3.5 w-3.5" /> Approve & Send Email
            </button>
            <button
              type="button"
              onClick={() => handleDecision('reject')}
              className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-500"
            >
              <XCircle className="h-3.5 w-3.5" /> Reject
            </button>
          </div>
        </div>
      )}

      {/* Result Output */}
      {execState && (
        <div className="glass-panel p-5">
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Execution Result
          </h4>
          <pre className="max-h-64 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-xs text-purple-100">
            {JSON.stringify(execState, null, 2)}
          </pre>
        </div>
      )}
    </div>
  )
}
