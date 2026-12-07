import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  Bot,
  Cpu,
  RefreshCw,
  Server,
  ShieldAlert,
  Wrench,
  ArrowRight,
} from 'lucide-react'
import { getHealthReady } from '../api/systemApi'
import { listMcpServers, listMcpTools } from '../api/mcpApi'
import {
  getMonitoringAlerts,
  getMonitoringExecutions,
  getMonitoringOverview,
} from '../api/monitoringApi'
import { extractApiError } from '../api/client'
import { useAuth } from '../context/AuthContext'
import { useSettings } from '../context/SettingsContext'
import StatCard from '../components/common/StatCard'
import StatusBadge from '../components/common/StatusBadge'
import {
  EmptyState,
  ErrorBanner,
  LoadingState,
  MissingApiNotice,
} from '../components/common/StateFeedback'

export default function DashboardPage() {
  const { isAuthenticated, isAdmin, user } = useAuth()
  const { provider, selectedModel } = useSettings()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [readiness, setReadiness] = useState(null)
  const [servers, setServers] = useState([])
  const [tools, setTools] = useState([])
  const [overview, setOverview] = useState(null)
  const [recentExecs, setRecentExecs] = useState([])
  const [alerts, setAlerts] = useState([])

  const loadDashboard = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const readyData = await getHealthReady()
      setReadiness(readyData)

      if (isAuthenticated) {
        const [srvRes, toolRes] = await Promise.all([listMcpServers(), listMcpTools()])
        setServers(srvRes?.servers || [])
        setTools(toolRes?.tools || [])

        if (isAdmin) {
          const [ovRes, exRes, alRes] = await Promise.all([
            getMonitoringOverview(),
            getMonitoringExecutions({ limit: 6 }),
            getMonitoringAlerts({ status: 'ACTIVE', limit: 5 }),
          ])
          setOverview(ovRes)
          setRecentExecs(exRes?.executions || [])
          setAlerts(alRes?.alerts || [])
        } else {
          setOverview(null)
          setRecentExecs([])
          setAlerts([])
        }
      } else {
        setServers([])
        setTools([])
        setOverview(null)
        setRecentExecs([])
        setAlerts([])
      }
    } catch (err) {
      setError(extractApiError(err, 'Failed to load dashboard telemetry'))
    } finally {
      setLoading(false)
    }
  }, [isAuthenticated, isAdmin])

  useEffect(() => {
    loadDashboard()
  }, [loadDashboard])

  const connectedServers = servers.filter((s) => s.status === 'connected').length

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="glass-panel relative overflow-hidden p-6">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
          <div>
            <p className="text-xs font-medium uppercase tracking-widest text-purple-500">
              Platform Telemetry
            </p>
            <h2 className="mt-1 text-2xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
              Synchronized{user?.user_id ? `, ` : ' '}
              {user?.user_id && <span className="gradient-text">{user.user_id}</span>}
            </h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Live status from FastAPI/Starlette runtime, MCP registries, and LangGraph orchestration.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={loadDashboard}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:border-purple-500/40 dark:border-white/10 dark:bg-white/5 dark:text-slate-200"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
            <Link
              to="/chat"
              className="gradient-pill inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white shadow-glow"
            >
              Open AI Chat
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={loadDashboard} />}
      {loading && <LoadingState label="Fetching live agent & MCP status..." />}

      {/* KPI Grid */}
      {!loading && (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard
            title="Agent Runtime"
            value={readiness?.status === 'ready' ? 'Online' : 'Degraded'}
            subtitle={`DB: ${readiness?.checks?.database ? 'OK' : 'Err'} · Vectors: ${readiness?.checks?.vector_store ? 'OK' : 'Err'}`}
            icon={Bot}
            accent={readiness?.status === 'ready' ? 'emerald' : 'rose'}
          />
          <StatCard
            title="LLM Provider & Model"
            value={provider}
            subtitle={selectedModel}
            icon={Cpu}
            accent="purple"
          />
          <StatCard
            title="Connected MCP Servers"
            value={isAuthenticated ? `${connectedServers} / ${servers.length}` : 'Auth Required'}
            subtitle={isAuthenticated ? 'Live from /mcp/servers' : 'Sign in to inspect servers'}
            icon={Server}
            accent={connectedServers > 0 ? 'emerald' : 'amber'}
          />
          <StatCard
            title="Available MCP Tools"
            value={isAuthenticated ? tools.length : 'Auth Required'}
            subtitle={isAuthenticated ? 'Discovered across connected servers' : 'Sign in to view tools'}
            icon={Wrench}
            accent="purple"
          />
        </div>
      )}

      {!isAuthenticated && !loading && (
        <EmptyState
          icon={ShieldAlert}
          title="Sign in to inspect MCP servers, tools, and recent activity"
          description="STRICT_AUTH_REQUIRED is enabled on the backend API. Authenticate with your account to query /mcp/servers, /mcp/tools, and workspace modules."
          action={
            <Link
              to="/login"
              className="gradient-pill inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white"
            >
              Sign In
            </Link>
          }
        />
      )}

      {/* Authenticated Middle Grid */}
      {isAuthenticated && !loading && (
        <div className="grid gap-6 lg:grid-cols-2">
          {/* MCP Servers Summary */}
          <div className="glass-panel p-5">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
                <Server className="h-4 w-4 text-purple-500" />
                Connected MCP Servers
              </h3>
              <Link
                to="/mcp-tools"
                className="text-xs font-medium text-purple-600 hover:underline dark:text-purple-400"
              >
                Manage Tools →
              </Link>
            </div>
            {servers.length === 0 ? (
              <p className="text-xs text-slate-500 dark:text-slate-400">
                No MCP servers registered in backend.
              </p>
            ) : (
              <div className="space-y-2.5">
                {servers.map((srv) => (
                  <div
                    key={srv.server_id}
                    className="flex items-center justify-between rounded-xl border border-slate-200/80 bg-slate-50/70 px-3.5 py-2.5 dark:border-white/[0.06] dark:bg-white/[0.02]"
                  >
                    <div>
                      <p className="text-xs font-semibold text-slate-900 dark:text-white">
                        {srv.server_name || srv.server_id}
                      </p>
                      <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        {srv.server_id} · {srv.transport} · {srv.tool_count || 0} tools
                      </p>
                    </div>
                    <StatusBadge label={srv.status} tone={srv.status} dot />
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Available Tools Summary */}
          <div className="glass-panel p-5">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
                <Wrench className="h-4 w-4 text-purple-500" />
                Discovered MCP Tools
              </h3>
              <span className="text-xs text-slate-500 dark:text-slate-400">{tools.length} active</span>
            </div>
            {tools.length === 0 ? (
              <p className="text-xs text-slate-500 dark:text-slate-400">No active MCP tools found.</p>
            ) : (
              <div className="max-h-60 space-y-2 overflow-y-auto pr-1">
                {tools.map((t) => (
                  <div
                    key={t.registered_name}
                    className="flex items-start justify-between gap-2 rounded-xl border border-slate-200/80 bg-slate-50/70 px-3 py-2 dark:border-white/[0.06] dark:bg-white/[0.02]"
                  >
                    <div className="min-w-0">
                      <p className="truncate font-mono text-xs font-semibold text-slate-900 dark:text-white">
                        {t.registered_name}
                      </p>
                      <p className="line-clamp-1 text-[11px] text-slate-500 dark:text-slate-400">
                        {t.description || 'No description provided'}
                      </p>
                    </div>
                    <StatusBadge label={t.permission || 'allow'} tone={t.permission || 'allow'} />
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Admin Telemetry / Recent Activity */}
      {isAuthenticated && !loading && (
        <div className="space-y-4">
          {isAdmin && overview ? (
            <div className="glass-panel p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
                  <Activity className="h-4 w-4 text-purple-500" />
                  Recent Backend Executions (Admin Overview)
                </h3>
                <div className="flex items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
                  <span>Total: {overview.total_executions ?? 0}</span>
                  <span>
                    Success: {((overview.success_rate ?? 0) * 100).toFixed(1)}%
                  </span>
                  <span>Tokens: {(overview.total_tokens ?? 0).toLocaleString()}</span>
                </div>
              </div>

              {alerts.length > 0 && (
                <div className="mb-4 space-y-2">
                  {alerts.map((al) => (
                    <div
                      key={al.alert_id}
                      className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-800 dark:text-amber-200"
                    >
                      <strong>{al.alert_type}</strong>: {al.message}
                    </div>
                  ))}
                </div>
              )}

              {recentExecs.length === 0 ? (
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  No recent execution telemetry recorded yet.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500 dark:border-white/10 dark:text-slate-400">
                        <th className="py-2 pr-3 font-medium">Route</th>
                        <th className="py-2 pr-3 font-medium">Agent / Tool</th>
                        <th className="py-2 pr-3 font-medium">Status</th>
                        <th className="py-2 pr-3 font-medium">Latency</th>
                        <th className="py-2 font-medium">Started</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/70 dark:divide-white/[0.06]">
                      {recentExecs.map((ex) => (
                        <tr key={ex.execution_id}>
                          <td className="py-2 pr-3 font-mono text-slate-800 dark:text-slate-200">
                            {ex.route}
                          </td>
                          <td className="py-2 pr-3 text-slate-600 dark:text-slate-400">
                            {ex.agent_name || ex.tool_name || '—'}
                          </td>
                          <td className="py-2 pr-3">
                            <StatusBadge label={ex.status} tone={ex.status} />
                          </td>
                          <td className="py-2 pr-3 font-mono text-slate-600 dark:text-slate-400">
                            {Number(ex.latency_ms || 0).toFixed(0)} ms
                          </td>
                          <td className="py-2 text-slate-500 dark:text-slate-400">
                            {String(ex.started_at || '').slice(0, 19).replace('T', ' ')}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ) : (
            <MissingApiNotice
              title="Non-Admin Activity & Unified Tool/Model Endpoints Not Exposed"
              endpointHint="GET /api/models · GET /api/tools/catalog · User-scoped GET /api/monitoring/executions"
              description="Execution metrics (/api/monitoring/*) require an Admin session in backend/app/mcp_api.py, and built-in tools (web_search, calculator, get_stock_price) + live LLM model lists are not yet exposed over dedicated HTTP routes."
            />
          )}
        </div>
      )}
    </div>
  )
}
