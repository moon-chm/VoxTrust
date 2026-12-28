import { useEffect, useState } from 'react'
import { type ResultPage, getResults } from './api'
import { Chart } from './Chart'
import { range } from './scale'
import { METRICS, type Metric, degradationName } from './names'
import { STRUCTURES } from './structures'

const SEEN_COLOR = '#d0d0d0'

function Choice<T extends string | number>(props: {
  label: string
  value: T
  options: { value: T; name: string }[]
  onChange: (value: T) => void
}) {
  return (
    <fieldset>
      <legend>{props.label}</legend>
      {props.options.map((o) => (
        <button key={o.value} aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
          {o.name}
        </button>
      ))}
    </fieldset>
  )
}

export function Results() {
  const [metric, setMetric] = useState<Metric>('dice')
  const [structure, setStructure] = useState<string>('rv')
  const [vendor, setVendor] = useState('')
  const [level, setLevel] = useState(3)
  const [model, setModel] = useState('')
  const [data, setData] = useState<ResultPage | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    const query: Record<string, string> = { metric, structure, level: String(level) }
    if (vendor) query.vendor = vendor
    if (model) query.model = model
    getResults(query)
      .then((found) => {
        if (cancelled) return
        setData(found)
        setError('')
      })
      .catch((reason) => !cancelled && setError(`Cannot load results (${reason.message})`))
    return () => {
      cancelled = true
    }
  }, [metric, structure, vendor, level, model])

  if (error) return <p className="banner error">{error}</p>
  if (!data) return <p className="empty">Loading results...</p>
  if (!data.available) return <p className="empty">{data.reason}</p>

  const color = `rgb(${STRUCTURES.find((s) => s.key === structure)!.rgb.join(',')})`
  const scale = range(data.metric, data.curves.flatMap((c) => [...c.seen, ...c.unseen]))
  const patients = Object.entries(data.patients)

  return (
    <div className="page">
      {data.sample && <p className="banner">Made-up sample data. These are not results.</p>}
      <h1>Results</h1>
      <p className="lead">{METRICS[metric].help} Level 0 is the original scan, level 5 the most damaged.</p>

      <div className="choices">
        <Choice
          label="Measure"
          value={metric}
          onChange={setMetric}
          options={Object.entries(METRICS).map(([value, m]) => ({ value: value as Metric, name: m.name }))}
        />
        <Choice
          label="Structure"
          value={structure}
          onChange={setStructure}
          options={STRUCTURES.map((s) => ({ value: s.key, name: s.name }))}
        />
        <Choice
          label="Unseen scanner maker"
          value={vendor}
          onChange={setVendor}
          options={[{ value: '', name: 'All' }, ...data.vendors.map((v) => ({ value: v, name: v }))]}
        />
        <Choice
          label="Level in table"
          value={level}
          onChange={setLevel}
          options={data.levels.map((n) => ({ value: n, name: String(n) }))}
        />
        {data.models.length > 1 && (
          <Choice
            label="Model"
            value={data.model}
            onChange={setModel}
            options={data.models.map((m) => ({ value: m, name: m }))}
          />
        )}
      </div>

      <p className="key">
        <span><i style={{ borderColor: SEEN_COLOR }} />Scanner makers used in training</span>
        <span><i style={{ borderColor: color, borderStyle: 'dashed' }} />Scanner makers not used in training</span>
        <span>Shading: 95% interval over patients</span>
      </p>

      <div className="charts">
        {data.curves.map((c) => (
          <Chart
            key={c.degradation}
            title={degradationName(c.degradation)}
            range={scale}
            lines={[
              { name: 'Used in training', color: SEEN_COLOR, dashed: false, points: c.seen },
              { name: 'Not used in training', color, dashed: true, points: c.unseen },
            ]}
          />
        ))}
      </div>

      <section>
        <h2>Level {level}, unseen scanners, most harmful first</h2>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Damage</th>
                <th>{METRICS[metric].name}</th>
                <th>95% interval</th>
                <th>Change from original</th>
                <th>Patients</th>
                <th>Run</th>
              </tr>
            </thead>
            <tbody>
              {data.ranking.map(({ degradation, value, change }) => (
                <tr key={degradation}>
                  <td>{degradationName(degradation)}</td>
                  {value ? (
                    <>
                      <td>{value.mean.toFixed(2)}</td>
                      <td>
                        {value.ci95_low === null ? 'none' : `${value.ci95_low.toFixed(2)} to ${value.ci95_high!.toFixed(2)}`}
                      </td>
                      <td>{change === null ? 'not measured' : change.toFixed(2)}</td>
                      <td>
                        {value.patients}
                        {value.patients_without_value > 0 && ` (${value.patients_without_value} without a value)`}
                      </td>
                      <td className="muted">{value.run_id}</td>
                    </>
                  ) : (
                    <td colSpan={5} className="muted">Not measured</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section>
        <h2>Does model disagreement find bad outlines?</h2>
        {data.uncertainty.length === 0 ? (
          <p className="muted">Not measured. This needs a run with five trained models.</p>
        ) : (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Scanners</th>
                  <th>Maker</th>
                  <th>Scans</th>
                  <th>Failures</th>
                  <th>Disagreement score</th>
                  <th>Rule checks score</th>
                </tr>
              </thead>
              <tbody>
                {data.uncertainty.map((r) => (
                  <tr key={r.set + r.vendor + r.condition}>
                    <td>{r.set === 'test_same_vendor' ? 'Used in training' : 'Not used in training'}</td>
                    <td>{r.vendor}</td>
                    <td>{r.condition}</td>
                    <td>{r.failures}</td>
                    <td>{r.agreement_auroc || 'not measured'}</td>
                    <td>{r.rules_auroc || 'not measured'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="hint">Score: 0.5 is guessing, 1.0 finds every failure first.</p>
          </div>
        )}
      </section>

      <p className="hint">
        Patients in these results:{' '}
        {patients
          .map(([name, n]) => {
            const [set, maker] = name.split(' vendor ')
            const seen = set === 'test_same_vendor' ? 'used' : 'not used'
            return `maker ${maker} (${seen} in training): ${n}`
          })
          .join(', ')}.
      </p>
    </div>
  )
}
