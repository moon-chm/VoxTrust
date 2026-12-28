import { useEffect, useState } from 'react'
import { discardUpload, runUpload, uploadPictures } from './api'

export const isPicture = (file: File) => /\.(png|jpe?g)$/i.test(file.name)

export function PictureStack({
  files,
  onChange,
}: {
  files: File[]
  onChange: (files: File[]) => void
}) {
  const [pixel, setPixel] = useState('')
  const [gap, setGap] = useState('')
  const [working, setWorking] = useState(false)
  const [error, setError] = useState('')
  const [urls, setUrls] = useState<string[]>([])

  useEffect(() => {
    const made = files.map((file) => URL.createObjectURL(file))
    setUrls(made)
    return () => made.forEach((url) => URL.revokeObjectURL(url))
  }, [files])

  const move = (from: number, to: number) => {
    const next = [...files]
    next.splice(to, 0, ...next.splice(from, 1))
    onChange(next)
  }

  const pixelOk = Number(pixel) >= 0.1 && Number(pixel) <= 5
  const gapOk = Number(gap) >= 1 && Number(gap) <= 30
  const enough = files.length >= 4 && files.length <= 40

  async function build() {
    setError('')
    setWorking(true)
    let id = ''
    try {
      id = (await uploadPictures(files, Number(pixel), Number(gap))).id
      const result = await runUpload(id, null, false)
      if (result.status === 'refuse') {
        setError(result.findings.map((f) => f.message).join('. '))
      } else if (window.location.hash === '#upload') {
        window.location.hash = `viewer/${result.id}`
      }
    } catch (reason) {
      if (id) discardUpload(id) // the next try sends the pictures again
      setError((reason as Error).message)
    }
    setWorking(false)
  }

  return (
    <div className="page narrow upload">
      <h1>3D preview from pictures</h1>
      <p className="lead">
        Pictures do not record sizes, so the result is a rough preview, marked for review.
      </p>
      {error && (
        <p className="banner error" role="alert">
          {error}
        </p>
      )}

      <p>
        Order the slices from the tip of the heart to its base. Use one moment of the heartbeat.
      </p>
      <ol className="slices">
        {files.map((file, index) => (
          <li key={`${file.name}-${index}`}>
            <span>{index + 1}</span>
            <img src={urls[index]} alt="" />
            <span className="name">{file.name}</span>
            <button disabled={working || index === 0} onClick={() => move(index, index - 1)}>
              Up
            </button>
            <button
              disabled={working || index === files.length - 1}
              onClick={() => move(index, index + 1)}
            >
              Down
            </button>
            <button disabled={working} onClick={() => onChange(files.filter((_, i) => i !== index))}>
              Remove
            </button>
          </li>
        ))}
      </ol>
      {!enough && <p className="banner error">Choose 4 to 40 pictures, one per slice.</p>}

      <div className="options">
        <label>
          Pixel size, mm (0.1 to 5)
          <input
            type="number"
            step="0.01"
            value={pixel}
            disabled={working}
            onChange={(event) => setPixel(event.target.value)}
          />
        </label>
        <label>
          Gap from slice to slice, mm (1 to 30)
          <input
            type="number"
            step="0.5"
            value={gap}
            disabled={working}
            onChange={(event) => setGap(event.target.value)}
          />
        </label>
      </div>
      <p className="muted">
        Take both numbers from the scan report. If the pictures were resized or screenshotted, the
        pixel size has changed. Volumes are only as right as these numbers.
      </p>

      <div className="buttons">
        <button className="action" disabled={working || !pixelOk || !gapOk || !enough} onClick={build}>
          {working ? 'Working' : 'Build preview'}
        </button>
        <button className="action quiet" disabled={working} onClick={() => onChange([])}>
          Start again
        </button>
      </div>
    </div>
  )
}
