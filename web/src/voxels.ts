/** One face of a voxel cube from the brand artwork, in the artwork's own units. */
export interface Face {
  fill: string
  points: [number, number][]
  cx: number
  cy: number
}

export interface Artwork {
  faces: Face[]
  x: number
  y: number
  width: number
  height: number
}

export function parseArtwork(svg: string): Artwork {
  const box = /viewBox="([^"]+)"/.exec(svg)
  if (!box) throw new Error('artwork has no viewBox')
  const [x, y, width, height] = box[1].split(/\s+/).map(Number)

  const faces: Face[] = []
  for (const [, fill, d] of svg.matchAll(/<path fill="(#[0-9a-fA-F]+)" d="([^"]+)"/g)) {
    const points = [...d.matchAll(/(-?[\d.]+) (-?[\d.]+)/g)].map(
      (m): [number, number] => [Number(m[1]), Number(m[2])],
    )
    const cx = points.reduce((sum, p) => sum + p[0], 0) / points.length
    const cy = points.reduce((sum, p) => sum + p[1], 0) / points.length
    faces.push({ fill, points, cx, cy })
  }
  return { faces, x, y, width, height }
}

/** Faces with the same key look the same apart from where they sit. */
export const shapeKey = ({ fill, points, cx, cy }: Face) =>
  `${fill} ${points.map(([x, y]) => `${Math.round((x - cx) * 2)},${Math.round((y - cy) * 2)}`).join(' ')}`

export const clamp01 = (value: number) => Math.min(1, Math.max(0, value))
export const easeOut = (t: number) => 1 - (1 - t) ** 3
