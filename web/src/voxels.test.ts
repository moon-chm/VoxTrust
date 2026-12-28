import { readFileSync } from 'node:fs'
import { describe, expect, it, test } from 'vitest'
import { parseArtwork, shapeKey } from './voxels'

test('reads every face of the brand artwork', () => {
  const art = parseArtwork(readFileSync('public/volume-dark.svg', 'utf8'))
  expect(art.faces).toHaveLength(4650)
  expect(art.width).toBeCloseTo(435.1)
  for (const face of art.faces) {
    expect(face.points.length).toBeGreaterThanOrEqual(3)
    expect(Number.isFinite(face.cx + face.cy)).toBe(true)
  }
})

describe('shapeKey', () => {
  it('matches a face moved elsewhere, but not another colour', () => {
    const face = { fill: '#fff', points: [[0, 0], [2, 0], [1, 2]] as [number, number][], cx: 1, cy: 2 / 3 }
    const moved = { ...face, points: face.points.map(([x, y]): [number, number] => [x + 10, y + 5]), cx: 11, cy: 2 / 3 + 5 }
    expect(shapeKey(moved)).toBe(shapeKey(face))
    expect(shapeKey({ ...face, fill: '#000' })).not.toBe(shapeKey(face))
  })
})
