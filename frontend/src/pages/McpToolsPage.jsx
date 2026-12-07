import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Play, Plus, RefreshCw, Server, ShieldAlert, Trash2, Wrench } from 'lucide-react'
import toast from 'react-hot-toast'
import { extractApiError } from '../api/client'
import {
  connectMcpServer,
  disconnectMcpServer,
  executeMcpTool,
  listMcpServers,
  listMcpTools,
  refreshMcpTools,
  registerMcpServer,
  removeMcpServer,
} from '../api/mcpApi'
import { useAuth } from '../context/AuthContext'
import StatusBadge from '../components/common/StatusBadge'
import {
  EmptyState,
  ErrorBanner,
  LoadingState,
  MissingApiNotice,
} from '../components/common/StateFeedback'

export default function McpToolsPage() {
  const { isAuthenticated, isAdmin } = useAuth()
  const [servers, setServers] = useState([])
  const [tools, setTools] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedTool, setSelectedTool] = useState('')
  const [argsJson, setArgsJson] = useState('{}')
  const [approvalId, setApprovalId] = useState('')
  const [executing, setExecuting] = useState(false)
  const [execResult, setExecResult] = useState(null)

  const [newSrvId, setNewSrvId] = useState('')
  const [newSrvName, setNewSrvName] = useState('')
  const [newTransport, setNewTransport] = useState('http')
  const [newTarget, setNewTarget] = useState('')
  const [newArgs, setNewArgs] = useState('')

  const loadMcp = useCallback(async () => {
    if (!isAuthenticated) {
      setLoading(false)
      return
    }
    setLoading(true)
    setError('')
    try {
      const [sRes, tRes] = await Promise.all([listMcpServers(), listMcpTools()])
      const srvList = sRes?.servers || []
      const toolList = tRes?.tools || []
      setServers(srvList)
      setTools(toolList)
      if (!selectedTool && toolList.length > 0) {
        setSelectedTool(toolList[0].registered_name)
      }
    } catch (err) {
      setError(extractApiError(err, 'Failed to load MCP registry'))
    } finally {
      setLoading(false)
    }
  }, [isAuthenticated, selectedTool])

  useEffect(() => {
    loadMcp()
  }, [loadMcp])

  const handleExecute = async (e) => {
    e.preventDefault()
    if (!selectedTool) return
    let parsedArgs = {}
    try {
      parsedArgs = argsJson.trim() ? JSON.parse(argsJson) : {}
    } catch {
      toast.error('Tool arguments must be valid JSON')
      return
    }
    setExecuting(true)
    setExecResult(null)
    try {
      const res = await executeMcpTool({
        toolName: selectedTool,
        args: parsedArgs,
        approvalId: approvalId.trim(),
      })
      setExecResult(res)
      toast.success(`Executed ${selectedTool}`)
    } catch (err) {
      const data = err?.response?.data
      setExecResult(data || { status: 'error', error: extractApiError(err) })
      toast.error(extractApiError(err, 'Tool execution failed'))
    } finally {
      setExecuting(false)
    }
  }

  const handleRegisterServer = async (e) => {
    e.preventDefault()
    if (!newSrvId.trim() || !newTarget.trim()) return
    const payload = {
      server_id: newSrvId.trim(),
      server_name: newSrvName.trim() || newSrvId.trim(),
      transport: newTransport,
      connect_now: true,
      overwrite: true,
    }
    if (newTransport === 'stdio') {
      payload.command = newTarget.trim()
      payload.args = newArgs.trim() ? newArgs.split(/\s+/) : []
    } else {
      payload.url = newTarget.trim()
    }
    try {
      await registerMcpServer(payload)
      toast.success(`Registered server ${newSrvId}`)
      setNewSrvId('')
      setNewSrvName('')
      setNewTarget('')
      setNewArgs('')
      loadMcp()
    } catch (err) {
      toast.error(extractApiError(err, 'Server registration failed'))
    }
  }

  if (!isAuthenticated) {
    return (
      <EmptyState
        icon={ShieldAlert}
        title="Sign in required for MCP Registry"
        description="Authenticate to inspect /mcp/servers, /mcp/tools, and execute MCP tools."
        action={
          <Link to="/login" className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white">
            Sign In
          </Link>
        }
      />
    )
  }

  const activeToolMeta = tools.find((t) => t.registered_name === selectedTool)

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} onRetry={loadMcp} />}
      {loading && <LoadingState label="Discovering MCP servers and tools..." />}

      {/* Registered Servers */}
      {!loading && (
        <div className="glass-panel p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
              <Server className="h-4 w-4 text-purple-500" />
              Registered MCP Servers ({servers.length})
            </h3>
            {isAdmin && (
              <button
                type="button"
                onClick={async () => {
                  try {
                    await refreshMcpTools()
                    toast.success('MCP tools refreshed')
                    loadMcp()
                  } catch (err) {
                    toast.error(extractApiError(err))
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-purple-500/40 dark:border-white/10 dark:text-slate-200"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh Tools
              </button>
            )}
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            {servers.map((s) => (
              <div
                key={s.server_id}
                className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-white/[0.08] dark:bg-white/[0.02]"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <p className="text-sm font-semibold text-slate-900 dark:text-white">
                      {s.server_name || s.server_id}
                    </p>
                    <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      {s.server_id} · {s.transport} · {s.tool_count || 0} tools
                    </p>
                  </div>
                  <StatusBadge label={s.status} tone={s.status} dot />
                </div>
                {s.description && (
                  <p className="mt-2 text-xs text-slate-600 dark:text-slate-400">{s.description}</p>
                )}
                {s.last_error && (
                  <p className="mt-2 rounded-lg bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-500">
                    {s.last_error}
                  </p>
                )}

                {isAdmin && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          await (s.status === 'connected'
                            ? disconnectMcpServer(s.server_id)
                            : connectMcpServer(s.server_id, true))
                          loadMcp()
                        } catch (err) {
                          toast.error(extractApiError(err))
                        }
                      }}
                      className="rounded-lg border border-slate-300 px-2.5 py-1 text-[11px] font-medium dark:border-white/15"
                    >
                      {s.status === 'connected' ? 'Disconnect' : 'Connect'}
                    </button>
                    {s.server_id !== 'utility_mcp' && (
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await removeMcpServer(s.server_id)
                            loadMcp()
                          } catch (err) {
                            toast.error(extractApiError(err))
                          }
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 px-2.5 py-1 text-[11px] font-medium text-rose-500"
                      >
                        <Trash2 className="h-3 w-3" /> Remove
                      </button>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Available Tools + Executor */}
      {!loading && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="glass-panel p-5">
            <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
              <Wrench className="h-4 w-4 text-purple-500" />
              Available Tools ({tools.length})
            </h3>
            <div className="max-h-96 space-y-2.5 overflow-y-auto pr-1">
              {tools.map((t) => (
                <button
                  key={t.registered_name}
                  type="button"
                  onClick={() => setSelectedTool(t.registered_name)}
                  className={`w-full rounded-xl border p-3 text-left transition ${
                    selectedTool === t.registered_name
                      ? 'border-purple-500/40 bg-purple-500/10'
                      : 'border-slate-200/80 bg-slate-50/70 hover:border-purple-500/30 dark:border-white/[0.06] dark:bg-white/[0.02]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-slate-900 dark:text-white">
                      {t.registered_name}
                    </span>
                    <StatusBadge label={t.permission || 'allow'} tone={t.permission || 'allow'} />
                  </div>
                  <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                    {t.description || 'No description'}
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-400">server: {t.server_id}</p>
                </button>
              ))}
            </div>
          </div>

          <div className="glass-panel p-5">
            <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
              <Play className="h-4 w-4 text-purple-500" />
              Execute MCP Tool (`POST /mcp/tools/execute`)
            </h3>
            <form onSubmit={handleExecute} className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Selected Tool
                </label>
                <input
                  type="text"
                  readOnly
                  value={selectedTool}
                  className="w-full rounded-xl border border-slate-200 bg-slate-100 px-3 py-2 font-mono text-xs dark:border-white/10 dark:bg-white/5 dark:text-white"
                />
              </div>
              {activeToolMeta?.input_schema && (
                <details className="rounded-xl border border-slate-200/80 px-3 py-2 text-xs dark:border-white/10">
                  <summary className="cursor-pointer font-medium text-slate-600 dark:text-slate-300">
                    Inspect Input Schema
                  </summary>
                  <pre className="mt-2 overflow-x-auto font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    {JSON.stringify(activeToolMeta.input_schema, null, 2)}
                  </pre>
                </details>
              )}
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Arguments (JSON)
                </label>
                <textarea
                  rows={4}
                  value={argsJson}
                  onChange={(e) => setArgsJson(e.target.value)}
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 font-mono text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                  HITL Approval ID (optional; required for HIGH/MEDIUM tools)
                </label>
                <input
                  type="text"
                  value={approvalId}
                  onChange={(e) => setApprovalId(e.target.value)}
                  placeholder="Verified approval_id from Approval Center"
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 font-mono text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
                />
              </div>
              <button
                type="submit"
                disabled={executing || !selectedTool}
                className="gradient-pill inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white shadow-glow disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {executing ? 'Executing...' : 'Run Tool'}
              </button>
            </form>

            {execResult && (
              <div className="mt-4 rounded-xl border border-slate-200/80 bg-slate-950 p-3.5 text-slate-100 dark:border-white/10">
                <div className="mb-2 flex items-center justify-between">
                  <StatusBadge label={execResult.status || 'result'} tone={execResult.status} />
                  {execResult.duration_ms != null && (
                    <span className="font-mono text-[11px] text-slate-400">
                      {Number(execResult.duration_ms).toFixed(1)} ms
                    </span>
                  )}
                </div>
                <pre className="max-h-56 overflow-auto font-mono text-xs text-purple-100">
                  {JSON.stringify(execResult, null, 2)}
                </pre>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Admin Register Server Form */}
      {isAdmin && (
        <div className="glass-panel p-5">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <Plus className="h-4 w-4 text-purple-500" />
            Register External MCP Server (`POST /mcp/servers`)
          </h3>
          <form onSubmit={handleRegisterServer} className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <input
              type="text"
              required
              placeholder="server_id"
              value={newSrvId}
              onChange={(e) => setNewSrvId(e.target.value)}
              className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
            />
            <input
              type="text"
              placeholder="Display Name"
              value={newSrvName}
              onChange={(e) => setNewSrvName(e.target.value)}
              className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
            />
            <select
              value={newTransport}
              onChange={(e) => setNewTransport(e.target.value)}
              className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
            >
              <option value="http">http</option>
              <option value="streamable_http">streamable_http</option>
              <option value="sse">sse</option>
              <option value="websocket">websocket</option>
              <option value="stdio">stdio</option>
            </select>
            <input
              type="text"
              required
              placeholder={newTransport === 'stdio' ? 'command (e.g. python)' : 'https://.../mcp'}
              value={newTarget}
              onChange={(e) => setNewTarget(e.target.value)}
              className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
            />
            <button
              type="submit"
              className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white"
            >
              Register & Connect
            </button>
          </form>
        </div>
      )}

      <MissingApiNotice
        title="Additional MCP Audit/Policy Endpoints Missing"
        endpointHint="GET /api/mcp/logs · PATCH /api/mcp/tools/{tool_name}/permission"
        description="Per-tool permission overrides and historical MCP execution log feeds are not yet exposed by backend/app/mcp_api.py."
      />
    </div>
  )
}
