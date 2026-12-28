import { describe, expect, it } from 'vitest'
import type { Point } from './api'
import { BOX, range, segments, yAt } from './scale'

const point = (mean: number): Point => ({
  mean,
  ci95_low: null,
  ci95_high: null,
  patients: 1,
  patients_without_value: 0,
  run_id: 'R-0',
})

describe('chart', () => {
  it('keeps overlap scores on a scale that ends at 1', () => {
    expect(range('dice', [point(0.63), null])).toEqual([0.6, 1])
    expect(range('volume_error_ml', [point(-4.2), point(7.5)])).toEqual([-5, 8])
    expect(range('hd95_mm', [])).toEqual([0, 1])
  })

  it('puts the top of the range at the top', () => {
    expect(yAt(1, [0, 1])).toBe(BOX.top)
    expect(yAt(0, [0, 1])).toBe(BOX.height - BOX.bottom)
  })

  it('does not draw across a level that was not measured', () => {
    expect(segments([point(1), point(1), null, point(1)])).toEqual([[0, 1], [3]])
  })
})
