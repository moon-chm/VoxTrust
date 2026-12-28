import { Niivue, SLICE_TYPE } from '@niivue/niivue'
import { useEffect, useRef, useState } from 'react'
import { fileUrl } from './api'
import { STRUCTURES } from './structures'

function useNiivue(load: (nv: Niivue) => Promise<void>) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const instance = useRef<Niivue | null>(null)
  const [error, setError] = useState('')
  const [ready, setReady] = useState(false)

  useEffect(() => {
    // A fresh canvas state per case: the parent remounts this component when the case changes.
    let cancelled = false
    const nv = new Niivue({ backColor: [0, 0, 0, 1], crosshairWidth: 0 })
    instance.current = nv
    nv.attachToCanvas(canvasRef.current!)
      .then(() => load(nv))
      .then(() => !cancelled && setReady(true))
      .catch((reason) => !cancelled && setError(String(reason)))
    return () => {
      cancelled = true
      nv.cleanup()
    }
  }, [])

  return { canvasRef, instance, error, ready }
}

type Mode = 'outline' | 'disagreement'

export function Slices({ caseId, files }: { caseId: string; files: string[] }) {
  const [mode, setMode] = useState<Mode>('outline')
  const hasMap = files.includes('disagreement.nii.gz')
  const { canvasRef, instance, error, ready } = useNiivue(async (nv) => {
    // One amber shade: the more models differ, the more solid it is.
    nv.addColormap('disagreement', {
      R: [255, 255, 255], G: [178, 178, 178], B: [36, 36, 36],
      A: [0, 110, 255], I: [0, 1, 255], // the first entry is clear: unanimous voxels
    })
    await nv.loadVolumes([
      { url: fileUrl(caseId, 'image.nii.gz'), name: 'image.nii.gz' },
      { url: fileUrl(caseId, 'mask.nii.gz'), name: 'mask.nii.gz', opacity: 0.55 },
      ...(hasMap
        ? [{ url: fileUrl(caseId, 'disagreement.nii.gz'), name: 'disagreement.nii.gz', opacity: 0 }]
        : []),
    ])
    if (hasMap) {
      const map = nv.volumes[2]
      map.colormap = 'disagreement'
      map.cal_min = 0.05 // unanimous voxels stay clear
      map.cal_max = 0.5
    }
    nv.volumes[1].setColormapLabel({
      R: [0, ...STRUCTURES.map((s) => s.rgb[0])],
      G: [0, ...STRUCTURES.map((s) => s.rgb[1])],
      B: [0, ...STRUCTURES.map((s) => s.rgb[2])],
      A: [0, 255, 255, 255],
      I: [0, ...STRUCTURES.map((s) => s.label)],
      labels: ['background', ...STRUCTURES.map((s) => s.name)],
    })
    nv.setSliceType(SLICE_TYPE.AXIAL)
    nv.updateGLVolume()
  })

  useEffect(() => {
    const nv = instance.current
    if (!ready || !nv || !hasMap) return
    nv.setOpacity(1, mode === 'outline' ? 0.55 : 0)
    nv.setOpacity(2, mode === 'disagreement' ? 0.85 : 0)
  }, [mode, ready])

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Slices</h2>
        <fieldset aria-label="Show on slices">
          <button aria-pressed={mode === 'outline'} onClick={() => setMode('outline')}>
            Outline
          </button>
          <button
            aria-pressed={mode === 'disagreement'}
            onClick={() => setMode('disagreement')}
            disabled={!hasMap}
          >
            Disagreement
          </button>
        </fieldset>
        {!hasMap && <span className="hint">Disagreement needs five models</span>}
      </div>
      <canvas ref={canvasRef} />
      <p className="hint">
        {mode === 'disagreement'
          ? 'Amber marks where the models differ. Stronger colour means more of them differ.'
          : 'Scroll to move through slices'}
      </p>
      {error && <p className="error">{error}</p>}
    </section>
  )
}

export function Model3D({
  caseId,
  files,
  hidden,
}: {
  caseId: string
  files: string[]
  hidden: Set<string>
}) {
  const present = STRUCTURES.filter((s) => files.includes(`${s.key}.obj`))
  const { canvasRef, instance, error, ready } = useNiivue(async (nv) => {
    nv.setSliceType(SLICE_TYPE.RENDER)
    await nv.loadMeshes(
      present.map((s) => ({
        url: fileUrl(caseId, `${s.key}.obj`),
        name: `${s.key}.obj`,
        rgba255: [s.rgb[0], s.rgb[1], s.rgb[2], 255],
      })),
    )
    nv.setRenderAzimuthElevation(160, 20)
  })

  useEffect(() => {
    const nv = instance.current
    if (!ready || !nv) return
    present.forEach((s, i) => {
      if (nv.meshes[i]) nv.meshes[i].visible = !hidden.has(s.key)
    })
    nv.drawScene()
  })

  return (
    <section className="panel">
      <h2>3D reconstruction</h2>
      <canvas ref={canvasRef} />
      <p className="hint">Drag to rotate. Surfaces are not smoothed.</p>
      {error && <p className="error">{error}</p>}
    </section>
  )
}
