const TONE_MAP = {
  success:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  connected:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  ready:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  executed:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  approved:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  completed:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  allow:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  low:
    'border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  warning:
    'border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  pending:
    'border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  medium:
    'border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  require_approval:
    'border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  interrupted:
    'border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  error:
    'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300',
  failed:
    'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300',
  rejected:
    'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300',
  denied:
    'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300',
  deny:
    'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300',
  high:
    'border-rose-500/25 bg-rose-500/10 text-rose-700 dark:text-rose-300',
  neutral:
    'border-slate-300/60 bg-slate-100 text-slate-700 dark:border-white/10 dark:bg-white/5 dark:text-slate-300',
  brand:
    'border-purple-500/30 bg-purple-500/15 text-purple-700 dark:text-purple-300',
}

export default function StatusBadge({ label, tone, dot = false }) {
  const key = String(tone || label || 'neutral').toLowerCase()
  const classes = TONE_MAP[key] || TONE_MAP.neutral

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${classes}`}
    >
      {dot && <span className="h-1.5 w-1.5 rounded-full bg-current" />}
      <span>{label}</span>
    </span>
  )
}
