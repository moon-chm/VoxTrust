import { useEffect, useState } from 'react'
import { type CaseRecord, type CaseSummary, type Status, getCase, listCases } from './api'
import { Model3D, Slices } from './Scans'
import { STRUCTURES } from './structures'

const STATUS: Record<Status, { mark: string; text: string }> = {
  accept: { mark: '✓', text: 'Accept: no check fired' },
  review: { mark: '!', text: 'Review' },
  refuse: { mark: '✕', text: 'Refused' },
  unreadable: { mark: '?', text: 'Unreadable' },
}

export function Viewer() {
  const [cases, setCases] = useState<CaseSummary[] | null>(null)
  const [selected, setSelected] = useState('')
  const [record, setRecord] = useState<CaseRecord | null>(null)
  const [hidden, setHidden] = useState(new Set<string>())
  const [error, setError] = useState('')

  useEffect(() => {
    listCases()
      .then((found) => {
        setCases(found)
        setSelected(found[0]?.id ?? '')
      })
      .catch((reason) => setError(`Cannot reach the VoxTrust server (${reason.message})`))
  }, [])

  useEffect(() => {
    if (!selected) return
    let cancelled = false
    setRecord(null)
    setError('')
    getCase(selected)
      .then((found) => !cancelled && setRecord(found))
      .catch((reason) => !cancelled && setError(`Cannot open ${selected} (${reason.message})`))
    return () => {
      cancelled = true
    }
  }, [selected])

  const toggle = (key: string) =>
    setHidden((current) => {
      const next = new Set(current)
      if (!next.delete(key)) next.add(key)
      return next
    })

  const gate = record?.gate
  const status = gate ? STATUS[gate.status] : null
  const hasScan = record?.files.includes('image.nii.gz') && record.files.includes('mask.nii.gz')

  return (
    <div className="viewer">
      <div className="toolbar">
        {cases && cases.length > 0 && (
          <label>
            Case
            <select value={selected} onChange={(event) => setSelected(event.target.value)}>
              {cases.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.id}
                </option>
              ))}
            </select>
          </label>
        )}
        {gate && status && (
          <span className={`status ${gate.status}`} role="status">
            <b>{status.mark}</b> {status.text}
          </span>
        )}
      </div>

      {error && <p className="banner error">{error}</p>}
      {cases?.length === 0 && (
        <p className="empty">
          No runs yet. Create one with <code>voxtrust run scan.nii.gz --out outputs/case01</code>
        </p>
      )}

      {record && (
        <div className="case" key={record.id}>
          {record.model?.model.endsWith('nnUNet_mnms') && (
            <p className="banner">
              Demo model, trained on all of M&amp;Ms. Do not report accuracy from these results.
            </p>
          )}
          {record.model?.model.startsWith('sample') && (
            <p className="banner">Made-up outlines and disagreement, to show the layout.</p>
          )}
          {gate && gate.findings.length > 0 && (
            <ul className="findings">
              {gate.findings.map((f) => (
                <li key={f.code + f.message} className={f.status}>
                  <b>{STATUS[f.status].mark}</b> {f.message}
                </li>
              ))}
            </ul>
          )}
          {hasScan ? (
            <>
              <div className="panels">
                <Slices caseId={record.id} files={record.files} />
                <Model3D caseId={record.id} files={record.files} hidden={hidden} />
              </div>
              <div className="legend">
                {STRUCTURES.map((s) => {
                  const found = record.structures?.[s.key]
                  return (
                    <button
                      key={s.key}
                      onClick={() => toggle(s.key)}
                      aria-pressed={!hidden.has(s.key)}
                      disabled={!found}
                      title="Show or hide in 3D"
                    >
                      <i style={{ background: `rgb(${s.rgb.join(',')})` }} />
                      {s.name}
                      <span>{found ? `${found.volume_ml.toFixed(1)} ml` : 'not found'}</span>
                    </button>
                  )
                })}
              </div>
            </>
          ) : (
            <p className="empty">This case was not processed, so there is nothing to show.</p>
          )}
          {record.model?.agreement && (
            <p className="agreement">
              Agreement between models (1.0 is identical):{' '}
              {STRUCTURES.map((s) => {
                const value = record.model!.agreement![s.key]
                return `${s.name} ${value === null || value === undefined ? 'not measured' : value.toFixed(2)}`
              }).join(', ')}
            </p>
          )}
          {gate && (
            <details>
              <summary>What was not checked</summary>
              <ul>
                {gate.not_checked.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </div>
  )
}
