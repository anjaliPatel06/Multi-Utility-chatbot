export default function StatCard({ title, value, subtitle, icon: Icon, accent = 'purple' }) {
  const accentRing =
    accent === 'emerald'
      ? 'text-emerald-500 bg-emerald-500/10 border-emerald-500/20'
      : accent === 'amber'
        ? 'text-amber-500 bg-amber-500/10 border-amber-500/20'
        : accent === 'rose'
          ? 'text-rose-500 bg-rose-500/10 border-rose-500/20'
          : 'text-purple-500 bg-purple-500/10 border-purple-500/20'

  return (
    <div className="glass-panel p-5 transition-all hover:border-purple-500/30">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
            {title}
          </p>
          <p className="mt-2 text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
            {value}
          </p>
          {subtitle && (
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>
          )}
        </div>
        {Icon && (
          <div className={`rounded-xl border p-2.5 ${accentRing}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </div>
  )
}
