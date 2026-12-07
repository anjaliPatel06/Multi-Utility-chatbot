import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Cpu, Globe, Moon, Shield, Sun } from 'lucide-react'
import toast from 'react-hot-toast'
import { getHealthReady } from '../api/systemApi'
import { extractApiError } from '../api/client'
import { useAuth } from '../context/AuthContext'
import { useSettings } from '../context/SettingsContext'
import { useTheme } from '../context/ThemeContext'
import StatusBadge from '../components/common/StatusBadge'
import { MissingApiNotice } from '../components/common/StateFeedback'

export default function SettingsPage() {
  const { theme, setTheme } = useTheme()
  const { user, isAuthenticated, logout } = useAuth()
  const {
    provider,
    availableModels,
    selectedModel,
    setSelectedModel,
    apiBaseUrl,
    updateApiBaseUrl,
  } = useSettings()

  const [urlInput, setUrlInput] = useState(apiBaseUrl)
  const [testing, setTesting] = useState(false)
  const [connResult, setConnResult] = useState(null)

  const handleSaveApiUrl = async (e) => {
    e.preventDefault()
    updateApiBaseUrl(urlInput)
    setTesting(true)
    try {
      const ready = await getHealthReady()
      setConnResult(ready)
      toast.success('Backend connection verified')
    } catch (err) {
      setConnResult(null)
      toast.error(extractApiError(err, 'Could not reach backend health endpoint'))
    } finally {
      setTesting(false)
    }
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <MissingApiNotice
        title="Model & Provider Discovery Endpoint Not Exposed"
        endpointHint="GET /api/models · POST /api/security/backup"
        description="The backend runs Groq via ChatGroq (qwen/qwen3.8-27b, openai/gpt-oss-20b, openai/gpt-oss-120b), and does not expose a dynamic /api/models configuration endpoint. Model selection here is sent with agent task / HITL resume payloads."
      />

      {/* Theme Settings */}
      <div className="glass-panel p-5">
        <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
          <Sun className="h-4 w-4 text-purple-500" />
          Appearance & Theme
        </h3>
        <div className="grid gap-3 sm:grid-cols-2">
          <button
            type="button"
            onClick={() => setTheme('dark')}
            className={`flex items-center justify-between rounded-xl border p-3.5 text-left transition ${
              theme === 'dark'
                ? 'border-purple-500 bg-purple-500/10'
                : 'border-slate-200 dark:border-white/10'
            }`}
          >
            <div className="flex items-center gap-2.5">
              <Moon className="h-4 w-4 text-purple-400" />
              <div>
                <p className="text-xs font-semibold text-slate-900 dark:text-white">Obsidian Dark</p>
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  Deep obsidian + violet ambient glow
                </p>
              </div>
            </div>
            {theme === 'dark' && <StatusBadge label="Active" tone="brand" />}
          </button>

          <button
            type="button"
            onClick={() => setTheme('light')}
            className={`flex items-center justify-between rounded-xl border p-3.5 text-left transition ${
              theme === 'light'
                ? 'border-purple-500 bg-purple-500/10'
                : 'border-slate-200 dark:border-white/10'
            }`}
          >
            <div className="flex items-center gap-2.5">
              <Sun className="h-4 w-4 text-amber-500" />
              <div>
                <p className="text-xs font-semibold text-slate-900 dark:text-white">Crisp Light</p>
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  Clean alabaster SaaS workspace
                </p>
              </div>
            </div>
            {theme === 'light' && <StatusBadge label="Active" tone="brand" />}
          </button>
        </div>
      </div>

      {/* Model & Provider Selection */}
      <div className="glass-panel p-5">
        <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
          <Cpu className="h-4 w-4 text-purple-500" />
          LLM Provider & Model Preference
        </h3>
        <div className="grid gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Configured Backend Provider
            </label>
            <input
              type="text"
              readOnly
              value={`${provider} (ChatGroq)`}
              className="w-full rounded-xl border border-slate-200 bg-slate-100 px-3 py-2 text-xs text-slate-700 dark:border-white/10 dark:bg-white/5 dark:text-slate-300"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Model Selection
            </label>
            <select
              value={selectedModel}
              onChange={(e) => {
                setSelectedModel(e.target.value)
                toast.success(`Model set to ${e.target.value}`)
              }}
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 font-mono text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
            >
              {availableModels.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* API Configuration */}
      <div className="glass-panel p-5">
        <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
          <Globe className="h-4 w-4 text-purple-500" />
          Backend API Configuration
        </h3>
        <form onSubmit={handleSaveApiUrl} className="space-y-3">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Backend Base URL (leave empty to use Vite dev proxy → `http://127.0.0.1:8001`)
            </label>
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="http://127.0.0.1:8001 (optional)"
                className="flex-1 rounded-xl border border-slate-200 bg-white px-3 py-2 font-mono text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
              />
              <button
                type="submit"
                disabled={testing}
                className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white"
              >
                {testing ? 'Testing...' : 'Save & Test /health/ready'}
              </button>
            </div>
          </div>
          {connResult && (
            <pre className="rounded-xl bg-slate-950 p-3 font-mono text-xs text-emerald-300">
              {JSON.stringify(connResult, null, 2)}
            </pre>
          )}
        </form>
      </div>

      {/* Session Card */}
      <div className="glass-panel flex flex-wrap items-center justify-between gap-3 p-5">
        <div className="flex items-center gap-3">
          <Shield className="h-5 w-5 text-purple-500" />
          <div>
            <p className="text-sm font-semibold text-slate-900 dark:text-white">
              {isAuthenticated ? `Signed in as ${user?.user_id}` : 'Not Signed In'}
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {isAuthenticated ? `Role: ${user?.role}` : 'Authenticate via JWT cookie or Bearer token'}
            </p>
          </div>
        </div>
        {isAuthenticated ? (
          <button
            type="button"
            onClick={() => logout().then(() => toast.success('Signed out'))}
            className="rounded-xl border border-rose-500/30 px-4 py-2 text-xs font-semibold text-rose-500 hover:bg-rose-500/10"
          >
            Sign Out
          </button>
        ) : (
          <Link to="/login" className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white">
            Sign In
          </Link>
        )}
      </div>
    </div>
  )
}
