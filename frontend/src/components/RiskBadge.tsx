import type { RiskLevel } from '../types/icu'

export function RiskBadge({ level }: { level: RiskLevel | string }) {
  const upper = level.toUpperCase()
  if (upper === 'CRITICAL') {
    return (
      <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-rose-500/15 text-rose-600 dark:text-rose-400 ring-1 ring-rose-500/30">
        <span className="w-1.5 h-1.5 rounded-full bg-rose-500 animate-pulse" />
        CRITICAL
      </span>
    )
  }
  if (upper === 'WARNING' || upper === 'EARLY_WARNING') {
    return (
      <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-500/15 text-amber-600 dark:text-amber-400 ring-1 ring-amber-500/30">
        <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
        {upper === 'EARLY_WARNING' ? 'EARLY WARN' : 'WARNING'}
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 ring-1 ring-emerald-500/30">
      <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
      STABLE
    </span>
  )
}
