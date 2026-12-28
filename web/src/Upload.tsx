import { type DragEvent, useRef, useState } from 'react'
import { type RunResult, type UploadInfo, discardUpload, runUpload, uploadScan } from './api'
import { PictureStack, isPicture } from './PictureStack'

interface Chosen {
  name: string
  megabytes: number
  info: UploadInfo
}

type Step = 'idle' | 'reading' | 'ready' | 'working' | 'refused'

export function Upload() {
  const [step, setStep] = useState<Step>('idle')
  const [chosen, setChosen] = useState<Chosen | null>(null)
  const [frame, setFrame] = useState(1)
  const [millimetres, setMillimetres] = useState(false)
  const [findings, setFindings] = useState<RunResult['findings']>([])
  const [error, setError] = useState('')
  const [over, setOver] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const [pictures, setPictures] = useState<File[]>([])

  async function choose(files: FileList | null) {
    const list = Array.from(files ?? [])
    if (!list.length || step === 'reading') return
    setError('')
    if (list.every(isPicture)) {
      // File names usually carry the slice number: "slice2" before "slice10".
      setPictures(list.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })))
      return
    }
    if (list.length > 1) {
      setError('Choose one scan file, or only PNG and JPG pictures.')
      return
    }
    const file = list[0]
    if (!/\.(nii|nii\.gz|zip)$/i.test(file.name)) {
      setError('Choose a .nii or .nii.gz file, a .zip of DICOM files, or PNG and JPG pictures.')
      return
    }
    setStep('reading')
    try {
      const info = await uploadScan(file)
      setChosen({ name: file.name, megabytes: file.size / 2 ** 20, info })
      setFrame(1)
      setMillimetres(false)
      setStep('ready')
    } catch (reason) {
      setError((reason as Error).message)
      setStep('idle')
    }
  }

  function reset() {
    // A refused file is already deleted on the server.
    if (chosen && step === 'ready') discardUpload(chosen.info.id)
    setChosen(null)
    setError('')
    setStep('idle')
  }

  async function build() {
    if (!chosen) return
    setError('')
    setStep('working')
    try {
      const { id, frames } = chosen.info
      const result = await runUpload(id, frames === null ? null : frame - 1, millimetres)
      if (result.status === 'refuse') {
        setFindings(result.findings)
        setStep('refused')
      } else {
        // Stay put if the user has moved to another page meanwhile.
        if (window.location.hash === '#upload') window.location.hash = `viewer/${result.id}`
      }
    } catch (reason) {
      setError((reason as Error).message)
      setStep('ready')
    }
  }

  const drop = (event: DragEvent) => {
    event.preventDefault()
    setOver(false)
    if (step === 'idle') void choose(event.dataTransfer.files)
  }

  if (pictures.length) {
    return <PictureStack files={pictures} onChange={setPictures} />
  }

  const info = chosen?.info
  const framesOk = !info?.frames || (Number.isInteger(frame) && frame >= 1 && frame <= info.frames)

  return (
    <div
      className="page narrow upload"
      onDragOver={(event) => event.preventDefault()}
      onDrop={drop}
    >
      <h1>Build a 3D model from a scan</h1>
      <p className="lead">Heart short-axis cine MRI. The file stays on this computer.</p>

      {error && (
        <p className="banner error" role="alert">
          {error}
        </p>
      )}
      {step === 'refused' && (
        <p className="banner error" role="alert">
          This scan was refused. No 3D model was built.
        </p>
      )}

      {!chosen ? (
        <>
          <div
            className={over ? 'drop over' : 'drop'}
            onDragEnter={() => setOver(true)}
            onDragLeave={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget as Node)) setOver(false)
            }}
          >
            <strong>{step === 'reading' ? 'Reading the file' : 'Drop a scan here'}</strong>
            <span>NIfTI (.nii, .nii.gz), a .zip of DICOM files, or PNG and JPG slices</span>
            <button
              className="action quiet"
              disabled={step === 'reading'}
              onClick={() => picker.current?.click()}
            >
              Choose files
            </button>
            <input
              ref={picker}
              type="file"
              accept=".nii,.gz,.zip,.png,.jpg,.jpeg"
              multiple
              hidden
              onChange={(event) => {
                void choose(event.target.files)
                event.target.value = ''
              }}
            />
          </div>
          <dl className="rows">
            <div>
              <dt>Works with</dt>
              <dd>Heart MRI, slices across the heart</dd>
            </div>
            <div>
              <dt>Does not work with</dt>
              <dd>Other views, other organs</dd>
            </div>
            <div>
              <dt>Before uploading</dt>
              <dd>Use scans you are allowed to use. DICOM names are not kept</dd>
            </div>
          </dl>
        </>
      ) : (
        <div className="file">
          <div>
            <strong>{chosen.name}</strong>
            <span>
              {chosen.megabytes.toFixed(1)} MB · {chosen.info.dimensions}D · {chosen.info.slices}{' '}
              slices
              {chosen.info.frames !== null && ` · ${chosen.info.frames} moments of the heartbeat`}
            </span>
          </div>
          <button className="action quiet" disabled={step === 'working'} onClick={reset}>
            {step === 'refused' ? 'Choose another file' : 'Remove'}
          </button>
        </div>
      )}

      {step === 'refused' && (
        <ul className="rows">
          {findings.map((f) => (
            <li key={f.code + f.message} className={f.status}>
              {f.message}
            </li>
          ))}
        </ul>
      )}

      {info && step !== 'refused' && (
        <div className="options">
          {info.frames !== null && (
            <label>
              Moment of the heartbeat (1 to {info.frames})
              <input
                type="number"
                min={1}
                max={info.frames}
                value={frame}
                disabled={step === 'working'}
                onChange={(event) => setFrame(Number(event.target.value))}
              />
            </label>
          )}
          {!info.units_recorded && (
            <div>
              <label className="check">
                <input
                  type="checkbox"
                  checked={millimetres}
                  disabled={step === 'working'}
                  onChange={(event) => setMillimetres(event.target.checked)}
                />
                This file is in millimetres
              </label>
              <p className="hint">Tick only if you know. The file does not say.</p>
            </div>
          )}
          <p className="model">
            Model
            <span>Public demo model</span>
          </p>
        </div>
      )}

      {step !== 'refused' && (
        <div>
          <button className="action" disabled={step !== 'ready' || !framesOk} onClick={build}>
            {step === 'working' ? 'Working' : 'Build 3D model'}
          </button>
          {step === 'working' && (
            <p className="hint" role="status">
              Checking the scan and outlining it. This can take a few minutes.
            </p>
          )}
        </div>
      )}
    </div>
  )
}
