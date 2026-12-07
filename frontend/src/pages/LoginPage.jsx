import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Lock, Sparkles, UserPlus, LogIn } from 'lucide-react'
import toast from 'react-hot-toast'
import { useAuth } from '../context/AuthContext'
import { extractApiError } from '../api/client'
import { ErrorBanner } from '../components/common/StateFeedback'

export default function LoginPage() {
  const [mode, setMode] = useState('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const { login, register } = useAuth()
  const navigate = useNavigate()

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setSubmitting(true)
    try {
      if (mode === 'login') {
        await login(username.trim(), password)
        toast.success(`Signed in as ${username.trim()}`)
        navigate('/')
      } else {
        await register(username.trim(), password)
        toast.success('Account registered! You can now sign in.')
        setMode('login')
        setPassword('')
      }
    } catch (err) {
      const msg = extractApiError(err, 'Authentication failed')
      setError(msg)
      toast.error(msg)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="mx-auto flex max-w-md flex-col justify-center py-10">
      <div className="glass-panel p-7">
        <div className="mb-6 text-center">
          <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl gradient-pill text-white shadow-glow">
            <Sparkles className="h-6 w-6" />
          </div>
          <h2 className="text-xl font-bold text-slate-900 dark:text-white">
            {mode === 'login' ? 'Sign in to ' : 'Create account on '}
            <span className="gradient-text">AgentOS</span>
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Authenticated via backend JWT (`POST /auth/login` & `/auth/register`)
          </p>
        </div>

        <div className="mb-5 grid grid-cols-2 gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1 dark:border-white/10 dark:bg-white/5">
          <button
            type="button"
            onClick={() => {
              setMode('login')
              setError('')
            }}
            className={`rounded-lg py-1.5 text-xs font-semibold transition ${
              mode === 'login'
                ? 'bg-white text-slate-900 shadow-sm dark:bg-obsidian-800 dark:text-white'
                : 'text-slate-500 dark:text-slate-400'
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('register')
              setError('')
            }}
            className={`rounded-lg py-1.5 text-xs font-semibold transition ${
              mode === 'register'
                ? 'bg-white text-slate-900 shadow-sm dark:bg-obsidian-800 dark:text-white'
                : 'text-slate-500 dark:text-slate-400'
            }`}
          >
            Register
          </button>
        </div>

        {error && (
          <div className="mb-4">
            <ErrorBanner message={error} />
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Username
            </label>
            <input
              type="text"
              required
              minLength={2}
              maxLength={64}
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="e.g. admin or john_doe"
              className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Password {mode === 'register' && <span className="text-slate-400">(8+ chars)</span>}
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
              <input
                type="password"
                required
                minLength={mode === 'register' ? 8 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full rounded-xl border border-slate-200 bg-white py-2.5 pl-9 pr-3.5 text-sm text-slate-900 outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="gradient-pill flex w-full items-center justify-center gap-2 rounded-xl py-2.5 text-sm font-semibold text-white shadow-glow transition disabled:opacity-60"
          >
            {mode === 'login' ? <LogIn className="h-4 w-4" /> : <UserPlus className="h-4 w-4" />}
            {submitting
              ? 'Please wait...'
              : mode === 'login'
                ? 'Sign In'
                : 'Create Standard Account'}
          </button>
        </form>
      </div>
    </div>
  )
}
