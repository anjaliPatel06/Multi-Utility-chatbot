import { AlertCircle, Info, RefreshCw } from 'lucide-react'

export function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div className="glass-panel flex flex-col items-center justify-center px-6 py-12 text-center">
      {Icon && (
        <div className="mb-3 rounded-2xl border border-purple-500/20 bg-purple-500/10 p-3 text-purple-500">
          <Icon className="h-6 w-6" />
        </div>
      )}
      <h3 className="text-sm font-semibold text-slate-900 dark:text-white">{title}</h3>
      {description && (
        <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">{description}</p>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function ErrorBanner({ message, onRetry }) {
  if (!message) return null
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-300">
      <div className="flex items-center gap-2.5">
        <AlertCircle className="h-4 w-4 shrink-0" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 px-2.5 py-1 text-xs font-medium hover:bg-rose-500/15"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </button>
      )}
    </div>
  )
}

export function LoadingState({ label = 'Loading data from backend...' }) {
  return (
    <div className="glass-panel flex items-center gap-3 px-5 py-6 text-sm text-slate-600 dark:text-slate-300">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-purple-500 border-t-transparent" />
      <span>{label}</span>
    </div>
  )
}

export function MissingApiNotice({ title, endpointHint, description }) {
  return (
    <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 px-4 py-3 text-xs text-amber-800 dark:text-amber-200">
      <div className="flex items-start gap-2.5">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
        <div className="space-y-1">
          <p className="font-semibold">{title}</p>
          <p className="text-amber-700/90 dark:text-amber-200/80">{description}</p>
          {endpointHint && (
            <p className="font-mono text-[11px] text-amber-700 dark:text-amber-300">
              Expected backend API: {endpointHint}
            </p>
          )}
        </div>
      </div>
    </div>
  )
}
