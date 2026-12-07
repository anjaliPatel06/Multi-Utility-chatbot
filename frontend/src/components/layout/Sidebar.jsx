import { NavLink, useNavigate } from 'react-router-dom'
import {
  Activity,
  Bot,
  CheckSquare,
  Database,
  LayoutDashboard,
  LogOut,
  Mail,
  MessageSquare,
  Plus,
  Settings,
  ShieldCheck,
  Sparkles,
  Wrench,
  X,
} from 'lucide-react'
import { useAuth } from '../../context/AuthContext'
import toast from 'react-hot-toast'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/chat', label: 'AI Chat', icon: MessageSquare },
  { to: '/knowledge-base', label: 'Knowledge Base', icon: Database },
  { to: '/mcp-tools', label: 'MCP Tools', icon: Wrench },
  { to: '/email-agent', label: 'Email Agent', icon: Mail },
  { to: '/approvals', label: 'Approval Center', icon: CheckSquare, badgeKey: 'approvals' },
  { to: '/guardrails', label: 'Guardrails', icon: ShieldCheck },
  { to: '/settings', label: 'Settings', icon: Settings },
]

export default function Sidebar({ mobileOpen, onClose }) {
  const { user, isAuthenticated, pendingApprovalsCount, logout } = useAuth()
  const navigate = useNavigate()

  const handleLogout = async () => {
    try {
      await logout()
      toast.success('Signed out')
      navigate('/login')
    } catch (err) {
      toast.error(err.message || 'Sign out error')
    }
  }

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-[#030215]/75 backdrop-blur-sm lg:hidden"
          onClick={onClose}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex h-screen w-64 shrink-0 flex-col border-r border-slate-200/80 bg-white transition-transform duration-200 dark:border-white/[0.08] dark:bg-[#16151E] lg:static lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Pinned Brand Header */}
        <div className="flex shrink-0 items-center justify-between px-4 py-4">
          <div className="flex items-center gap-2.5">
            <div className="gradient-pill flex h-8 w-8 items-center justify-center rounded-xl text-white">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-1.5">
                <span className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
                  AgentOS
                </span>
                <span className="rounded-md border border-[#6338AC]/45 bg-[#1B0E45]/40 px-1.5 py-0.5 text-[10px] font-medium text-[#E47AC6]">
                  v2.0
                </span>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">Multi-Utility AI</p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-white/5 lg:hidden"
            aria-label="Close sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Pinned New Session Action */}
        <div className="shrink-0 px-3 pb-3">
          <button
            type="button"
            onClick={() => {
              navigate('/chat?new=' + Date.now())
              onClose?.()
            }}
            className="flex w-full items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-xs font-medium text-slate-700 transition hover:border-[#C051CE]/50 dark:border-white/[0.08] dark:bg-[#04031A]/80 dark:text-slate-200 dark:hover:bg-[#1B0E45]/50"
          >
            <span className="flex items-center gap-2">
              <Plus className="h-3.5 w-3.5 text-[#E47AC6]" />
              New AI Session
            </span>
            <Bot className="h-3.5 w-3.5 text-[#6338AC]" />
          </button>
        </div>

        {/* Internally Scrollable Sidebar Links */}
        <nav className="min-h-0 flex-1 space-y-1 overflow-y-auto px-3 py-2">
          <p className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500">
            Workspace Modules
          </p>
          {NAV_ITEMS.map(({ to, label, icon: Icon, end, badgeKey }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={onClose}
              className={({ isActive }) =>
                `group flex items-center justify-between rounded-xl px-3 py-2.5 text-sm font-medium transition-all ${
                  isActive
                    ? 'nav-active-pill text-purple-700 dark:text-white'
                    : 'border border-transparent text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-white/[0.04] dark:hover:text-slate-100'
                }`
              }
            >
              {({ isActive }) => (
                <>
                  <span className="flex items-center gap-2.5">
                    <Icon
                      className={`h-4 w-4 ${
                        isActive
                          ? 'text-purple-600 dark:text-[#E47AC6]'
                          : 'text-slate-400 group-hover:text-slate-600 dark:group-hover:text-[#C051CE]'
                      }`}
                    />
                    <span>{label}</span>
                  </span>
                  {badgeKey === 'approvals' && pendingApprovalsCount > 0 && (
                    <span className="rounded-full border border-[#E47AC6]/35 bg-[#1B0E45]/70 px-2 py-0.5 text-[11px] font-semibold text-[#E47AC6]">
                      {pendingApprovalsCount}
                    </span>
                  )}
                </>
              )}
            </NavLink>
          ))}
        </nav>

        {/* Pinned Bottom User Profile Card */}
        <div className="shrink-0 border-t border-slate-200/80 p-3 dark:border-white/[0.08]">
          {isAuthenticated ? (
            <div className="flex items-center justify-between rounded-xl border border-slate-200/80 bg-slate-50 px-3 py-2.5 dark:border-white/[0.08] dark:bg-[#04031A]/85">
              <div className="min-w-0">
                <p className="truncate text-xs font-semibold text-slate-900 dark:text-white">
                  {user?.user_id}
                </p>
                <p className="flex items-center gap-1.5 text-[11px] text-emerald-600 dark:text-emerald-400">
                  <Activity className="h-3 w-3" />
                  <span className="capitalize">{user?.role || 'user'} session</span>
                </p>
              </div>
              <button
                type="button"
                onClick={handleLogout}
                title="Sign out"
                className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-500/15 hover:text-rose-400 dark:text-slate-400"
              >
                <LogOut className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => {
                navigate('/login')
                onClose?.()
              }}
              className="gradient-pill w-full rounded-xl px-3 py-2 text-xs font-semibold text-white transition"
            >
              Sign In to Connect
            </button>
          )}
        </div>
      </aside>
    </>
  )
}
