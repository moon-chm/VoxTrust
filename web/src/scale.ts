import type { Point } from './api'

export const BOX = { width: 260, height: 160, left: 34, right: 8, top: 8, bottom: 22 }

/** One vertical range for all charts on the page, so that their slopes can be compared. */
export function range(metric: string, points: (Point | null)[]): [number, number] {
  const values = points.flatMap((p) => (p ? [p.mean, p.ci95_low ?? p.mean, p.ci95_high ?? p.mean] : []))
  if (!values.length) return [0, 1]
  const low = Math.min(...values)
  const high = Math.max(...values)
  if (metric === 'dice' || metric === 'nsd') return [Math.max(0, Math.floor(low * 10) / 10), 1]
  const bottom = Math.floor(Math.min(0, low))
  return [bottom, Math.max(bottom + 1, Math.ceil(high))]
}

export const xAt = (index: number, count: number) =>
  BOX.left + (index * (BOX.width - BOX.left - BOX.right)) / Math.max(1, count - 1)

export const yAt = (value: number, [low, high]: [number, number]) =>
  BOX.top + ((high - value) / (high - low)) * (BOX.height - BOX.top - BOX.bottom)

/** Runs of measured levels. A level that was not measured breaks the line. */
export function segments(points: (Point | null)[]): number[][] {
  const runs: number[][] = [[]]
  points.forEach((p, i) => (p ? runs[runs.length - 1].push(i) : runs.push([])))
  return runs.filter((run) => run.length > 0)
}
