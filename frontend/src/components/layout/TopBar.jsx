import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { Menu, Moon, Shield, Sun } from 'lucide-react'
import { getHealthReady } from '../../api/systemApi'
import { useAuth } from '../../context/AuthContext'
import { useSettings } from '../../context/SettingsContext'
import { useTheme } from '../../context/ThemeContext'
import StatusBadge from '../common/StatusBadge'

const ROUTE_TITLES = {
  '/': 'Agent Control Dashboard',
  '/chat': 'AI Chat & Multi-Agent Workspace',
  '/knowledge-base': 'Knowledge Base (RAG)',
  '/mcp-tools': 'MCP Server & Tool Registry',
  '/email-agent': 'Email Agent',
  '/approvals': 'Human-in-the-Loop Approval Center',
  '/guardrails': 'Guardrails & Security Audits',
  '/settings': 'Platform Settings',
  '/login': 'Sign In / Register',
}

export default function TopBar({ onOpenSidebar }) {
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const { theme, toggleTheme } = useTheme()
  const { isAuthenticated, isAdmin } = useAuth()
  const { selectedModel } = useSettings()
  const [healthStatus, setHealthStatus] = useState('checking')

  useEffect(() => {
    let active = true
    const check = async () => {
      try {
        const res = await getHealthReady()
        if (active) setHealthStatus(res?.status || 'ready')
      } catch {
        if (active) setHealthStatus('offline')
      }
    }
    check()
    const id = setInterval(check, 30000)
    return () => {
      active = false
      clearInterval(id)
    }
  }, [])

  const pageTitle = ROUTE_TITLES[pathname] || 'Multi-Utility AI'

  return (
    <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between border-b border-slate-200/80 bg-white/80 px-4 backdrop-blur-xl dark:border-white/[0.08] dark:bg-[#04031A]/75 sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenSidebar}
          className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/5 lg:hidden"
          aria-label="Open menu"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div className="flex items-center gap-2.5">
          <h1 className="text-sm font-semibold text-slate-900 dark:text-white sm:text-base">
            {pageTitle}
          </h1>
          <span className="hidden rounded-lg border border-slate-200 bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-600 dark:border-white/10 dark:bg-white/5 dark:text-slate-300 md:inline-block">
            {selectedModel}
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        <StatusBadge
          label={healthStatus === 'ready' ? 'API Ready' : healthStatus === 'checking' ? 'Checking' : 'API Unreachable'}
          tone={healthStatus === 'ready' ? 'connected' : healthStatus === 'checking' ? 'neutral' : 'error'}
          dot
        />

        {isAdmin && (
          <span className="hidden items-center gap-1 rounded-full border border-purple-500/30 bg-purple-500/15 px-2.5 py-0.5 text-xs font-medium text-purple-600 dark:text-purple-300 sm:inline-flex">
            <Shield className="h-3 w-3" />
            Admin
          </span>
        )}

        <button
          type="button"
          onClick={toggleTheme}
          title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          className="rounded-xl border border-slate-200 bg-white p-2 text-slate-600 transition hover:border-purple-500/40 hover:text-purple-600 dark:border-white/10 dark:bg-white/5 dark:text-slate-300 dark:hover:text-purple-300"
        >
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>

        {!isAuthenticated && pathname !== '/login' && (
          <button
            type="button"
            onClick={() => navigate('/login')}
            className="gradient-pill rounded-xl px-3 py-1.5 text-xs font-semibold text-white shadow-glow"
          >
            Sign In
          </button>
        )}
      </div>
    </header>
  )
}
