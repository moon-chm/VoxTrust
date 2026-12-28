import type { Point } from './api'
import { BOX, segments, xAt, yAt } from './scale'

interface Line {
  name: string
  color: string
  dashed: boolean
  points: (Point | null)[]
}

const value = (v: number) => v.toFixed(2)

export function Chart({ title, range, lines }: { title: string; range: [number, number]; lines: Line[] }) {
  const count = lines[0].points.length
  const measured = lines.some((line) => line.points.slice(1).some(Boolean))
  const ticks = [range[1], (range[0] + range[1]) / 2, range[0]]

  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      {!measured && <p className="hint">Not measured</p>}
      <svg viewBox={`0 0 ${BOX.width} ${BOX.height}`} role="img" aria-label={`${title}, by level`}>
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid" x1={BOX.left} x2={BOX.width - BOX.right} y1={yAt(t, range)} y2={yAt(t, range)} />
            <text x={0} y={yAt(t, range) + 4}>
              {t.toFixed(range[1] - range[0] > 3 ? 0 : 2)}
            </text>
          </g>
        ))}
        {Array.from({ length: count }, (_, i) => (
          <text key={i} x={xAt(i, count)} y={BOX.height - 6} textAnchor="middle">
            {i}
          </text>
        ))}
        {lines.map((line) => (
          <g key={line.name}>
            {segments(line.points).map((run) => {
              const at = (i: number, v: number) => `${xAt(i, count)},${yAt(v, range)}`
              const band = [
                ...run.map((i) => at(i, line.points[i]!.ci95_high ?? line.points[i]!.mean)),
                ...[...run].reverse().map((i) => at(i, line.points[i]!.ci95_low ?? line.points[i]!.mean)),
              ]
              return (
                <g key={run[0]}>
                  <polygon points={band.join(' ')} fill={line.color} fillOpacity={0.15} />
                  <polyline
                    points={run.map((i) => at(i, line.points[i]!.mean)).join(' ')}
                    fill="none"
                    stroke={line.color}
                    strokeWidth={1.75}
                    strokeDasharray={line.dashed ? '5 3' : undefined}
                  />
                </g>
              )
            })}
            {line.points.map(
              (p, i) =>
                p && (
                  <circle key={i} cx={xAt(i, count)} cy={yAt(p.mean, range)} r={3} fill={line.color}>
                    <title>
                      {`${line.name}, level ${i}: ${value(p.mean)}` +
                        (p.ci95_low === null ? '' : ` (95% ${value(p.ci95_low)} to ${value(p.ci95_high!)})`) +
                        `, ${p.patients} patients, ${p.run_id}`}
                    </title>
                  </circle>
                ),
            )}
          </g>
        ))}
      </svg>
    </figure>
  )
}
