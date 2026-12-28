import { useEffect, useRef } from 'react'
import { type Artwork, type Face, clamp01, easeOut, parseArtwork, shapeKey } from './voxels'

const INTRO_MS = 2200
const EXIT_MS = 800
const POINTER_RADIUS = 34
/** Faces right of this share of the width come to rest and are cached as one bitmap. */
const SOLID_FROM = 0.3

interface Sprite {
  image: HTMLCanvasElement
  ox: number // where the face's centre sits inside the image
  oy: number
}

/**
 * The banner's voxel volume, drawn face by face so it can assemble, drift and disperse.
 * Offsets vary smoothly with position, so the faces of one cube stay together.
 */
export function VoxelField({ leaving, onGone }: { leaving: boolean; onGone: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const exit = useRef({ leaving, onGone })
  exit.current = { leaving, onGone }

  useEffect(() => {
    const canvas = canvasRef.current!
    const context = canvas.getContext('2d')!
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const abort = new AbortController()
    let art: Artwork | null = null
    let frame = 0
    let start = 0
    let exitStart = 0
    let done = false
    let scale = 1
    let left = 0
    let top = 0
    const pointer = { x: 1e6, y: 1e6 }
    const solid = document.createElement('canvas')
    let cached = false
    // Thousands of faces share a few dozen shapes: each is drawn once, then copied every frame.
    let sprites = new Map<Face, Sprite>()

    const makeSprites = (unit: number) => {
      const made = new Map<string, Sprite>()
      sprites = new Map()
      for (const face of art!.faces) {
        const key = shapeKey(face)
        let sprite = made.get(key)
        if (!sprite) {
          const local = face.points.map(([x, y]) => [x - face.cx, y - face.cy])
          const xs = local.map((p) => p[0])
          const ys = local.map((p) => p[1])
          const ox = (1 - Math.min(...xs)) * unit // one unit of room for the outline
          const oy = (1 - Math.min(...ys)) * unit
          const image = document.createElement('canvas')
          image.width = Math.ceil(ox + (Math.max(...xs) + 1) * unit)
          image.height = Math.ceil(oy + (Math.max(...ys) + 1) * unit)
          const pen = image.getContext('2d')!
          pen.setTransform(unit, 0, 0, unit, ox, oy)
          pen.beginPath()
          local.forEach(([x, y], i) => (i ? pen.lineTo(x, y) : pen.moveTo(x, y)))
          pen.closePath()
          pen.fillStyle = face.fill
          pen.fill()
          pen.strokeStyle = '#000'
          pen.lineWidth = 0.7
          pen.lineJoin = 'round'
          pen.stroke()
          sprite = { image, ox, oy }
          made.set(key, sprite)
        }
        sprites.set(face, sprite)
      }
    }

    const layout = () => {
      if (!art) return
      const { clientWidth: w, clientHeight: h } = canvas
      const ratio = window.devicePixelRatio || 1
      canvas.width = w * ratio
      canvas.height = h * ratio
      const narrow = w < 760
      scale = narrow ? (w * 1.15) / art.width : Math.min((w * 0.66) / art.width, (h * 0.86) / art.height)
      left = narrow ? -w * 0.05 : w - art.width * scale * 0.98
      top = narrow ? h * 0.14 : h * 0.53 - (art.height * scale) / 2
      solid.width = canvas.width
      solid.height = canvas.height
      cached = false
      makeSprites(scale * ratio)
    }

    const paint = (
      target: CanvasRenderingContext2D,
      from: number,
      to: number,
      now: number,
      elapsed: number,
      out: number,
    ) => {
      const ratio = window.devicePixelRatio || 1

      for (const face of art!.faces) {
        const across = (face.cx - art!.x) / art!.width // 0 at the sparse tail, 1 at the solid end
        if (across < from || across >= to) continue
        // Intro: the solid end lands first and the tail streams in after it.
        const p = easeOut(clamp01((elapsed / INTRO_MS - (1 - across) * 0.45) / 0.55))
        const leave = easeOut(clamp01((out - across * 0.35) / 0.65))
        const visible = p * (1 - leave)
        if (visible <= 0.01) continue

        const phase = face.cx * 0.045 + face.cy * 0.06
        let dx = -(1 - p) * (90 + 40 * Math.sin(phase)) - leave * (120 + 60 * Math.cos(phase))
        let dy = (1 - p) * 55 * Math.cos(phase * 0.8) + leave * 50 * Math.sin(phase)
        if (!still && across < SOLID_FROM) {
          // Drift and pointer push fade to nothing where the cached solid part begins.
          const loose = (1 - across / SOLID_FROM) ** 2
          dx += Math.sin(now / 1400 + phase) * 6 * loose
          dy += Math.cos(now / 1700 + phase * 1.3) * 6 * loose
          const px = face.cx - pointer.x
          const py = face.cy - pointer.y
          const distance = Math.hypot(px, py)
          if (distance < POINTER_RADIUS && distance > 0) {
            const push = (1 - distance / POINTER_RADIUS) ** 2 * 14 * Math.min(1, loose * 3)
            dx += (px / distance) * push
            dy += (py / distance) * push
          }
        }

        const size = 0.35 + 0.65 * visible
        const { image, ox, oy } = sprites.get(face)!
        target.globalAlpha = visible
        target.drawImage(
          image,
          (left + (face.cx + dx - art!.x) * scale) * ratio - ox * size,
          (top + (face.cy + dy - art!.y) * scale) * ratio - oy * size,
          image.width * size,
          image.height * size,
        )
      }
      target.globalAlpha = 1
    }

    const draw = (now: number) => {
      if (!art) return
      start ||= now
      const elapsed = still ? INTRO_MS : now - start
      if (exit.current.leaving) exitStart ||= now
      const out = exitStart ? clamp01((now - exitStart) / (still ? 1 : EXIT_MS)) : 0

      context.setTransform(1, 0, 0, 1, 0, 0)
      context.clearRect(0, 0, canvas.width, canvas.height)
      if (elapsed < INTRO_MS || out > 0) {
        paint(context, -Infinity, Infinity, now, elapsed, out)
        return
      }
      if (!cached) {
        const layer = solid.getContext('2d')!
        layer.setTransform(1, 0, 0, 1, 0, 0)
        layer.clearRect(0, 0, solid.width, solid.height)
        paint(layer, SOLID_FROM, Infinity, now, elapsed, 0)
        cached = true
      }
      context.drawImage(solid, 0, 0)
      paint(context, -Infinity, SOLID_FROM, now, elapsed, 0)
    }

    const tick = (now: number) => {
      draw(now)
      if (!done && exitStart && now - exitStart >= (still ? 1 : EXIT_MS)) {
        done = true
        exit.current.onGone()
      }
      frame = requestAnimationFrame(tick)
    }

    const move = (event: PointerEvent) => {
      if (!art) return
      const box = canvas.getBoundingClientRect()
      pointer.x = (event.clientX - box.left - left) / scale + art.x
      pointer.y = (event.clientY - box.top - top) / scale + art.y
    }

    fetch('/volume-dark.svg', { signal: abort.signal })
      .then((response) => response.text())
      .then((svg) => {
        art = parseArtwork(svg)
        layout()
        frame = requestAnimationFrame(tick)
      })
      .catch((reason) => {
        // Without the artwork the page still works: the timer below handles leaving.
        if (!abort.signal.aborted) console.warn('Voxel artwork not loaded', reason)
      })

    window.addEventListener('resize', layout)
    window.addEventListener('pointermove', move)
    return () => {
      abort.abort()
      cancelAnimationFrame(frame)
      window.removeEventListener('resize', layout)
      window.removeEventListener('pointermove', move)
    }
    // The animation reads changing props through `exit`, so it is set up once.
  }, [])

  // If the artwork never loaded, there is nothing to animate out.
  useEffect(() => {
    if (!leaving) return
    const fallback = window.setTimeout(() => exit.current.onGone(), EXIT_MS + 400)
    return () => window.clearTimeout(fallback)
  }, [leaving])

  return <canvas ref={canvasRef} className="voxels" aria-hidden="true" />
}
