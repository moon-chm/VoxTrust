export const METRICS = {
  dice: { name: 'Dice overlap', help: 'Overlap with the expert outline. 1.0 is a full match.' },
  nsd: {
    name: 'Surface Dice, 2 mm',
    help: 'Share of the outline within 2 mm of the expert outline. 1.0 is all of it.',
  },
  hd95_mm: {
    name: 'Surface distance, mm',
    help: 'Distance to the expert outline, 95th percentile. Smaller is better.',
  },
  volume_error_ml: {
    name: 'Volume error, ml',
    help: 'Model volume minus expert volume. Zero is best.',
  },
} as const

export type Metric = keyof typeof METRICS

export const DEGRADATION_NAMES: Record<string, string> = {
  rician_noise: 'Noise',
  bias_field: 'Uneven brightness',
  blur: 'Blur',
  low_resolution: 'Low resolution',
  motion: 'Motion',
  ghosting: 'Ghosting',
  thick_slices: 'Thick slices',
  slice_shift: 'Shifted slices',
}

export const degradationName = (key: string) => DEGRADATION_NAMES[key] ?? key
