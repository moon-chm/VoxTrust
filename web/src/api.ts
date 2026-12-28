export type Status = 'accept' | 'review' | 'refuse' | 'unreadable'

export interface CaseSummary {
  id: string
  status: Status
}

export interface CaseRecord {
  id: string
  files: string[]
  source: string
  frame: number | null
  model?: { model: string; variant?: string; agreement?: Record<string, number | null> }
  structures?: Record<string, { volume_ml: number }>
  gate: {
    status: Status
    findings: { code: string; status: Status; message: string }[]
    not_checked: string[]
  }
}

async function get<T>(url: string): Promise<T> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`)
  return response.json() as Promise<T>
}

export const listCases = () => get<CaseSummary[]>('/api/cases')
export const getCase = (id: string) => get<CaseRecord>(`/api/cases/${encodeURIComponent(id)}`)
export const fileUrl = (id: string, name: string) =>
  `/api/cases/${encodeURIComponent(id)}/files/${name}`

export interface Point {
  mean: number
  ci95_low: number | null
  ci95_high: number | null
  patients: number
  patients_without_value: number
  run_id: string
}

export type ResultPage =
  | { available: false; reason: string }
  | {
      available: true
      sample: boolean
      metric: string
      structure: string
      vendor: string | null
      level: number
      model: string
      models: string[]
      vendors: string[]
      levels: number[]
      patients: Record<string, number>
      curves: { degradation: string; seen: (Point | null)[]; unseen: (Point | null)[] }[]
      ranking: { degradation: string; value: Point | null; change: number | null }[]
      uncertainty: Record<string, string>[]
    }

export interface AskReply {
  answer: string
  warnings: string[]
  sources: {
    run_id: string
    metric: string
    structure: string
    set: string
    degradation: string
    level: number
    mean: number
    patients: number
    change: boolean
  }[]
}

export const getResults = (query: Record<string, string>) =>
  get<ResultPage>(`/api/results?${new URLSearchParams(query)}`)

export async function askQuestion(question: string): Promise<AskReply> {
  const response = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown } | null
    throw new Error(typeof body?.detail === 'string' ? body.detail : response.statusText)
  }
  return response.json() as Promise<AskReply>
}

export interface UploadInfo {
  id: string
  dimensions: number
  slices: number
  frames: number | null
  units_recorded: boolean
}

export interface RunResult {
  id: string
  status: Status
  findings: CaseRecord['gate']['findings']
}

async function send<T>(url: string, init: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown } | null
    throw new Error(typeof body?.detail === 'string' ? body.detail : response.statusText)
  }
  return response.json() as Promise<T>
}

export const uploadScan = (file: File) =>
  send<UploadInfo>('/api/uploads', {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: file,
  })

export const discardUpload = (id: string) =>
  void fetch(`/api/uploads/${encodeURIComponent(id)}`, { method: 'DELETE' })

export const runUpload = (id: string, frame: number | null, unitsMm: boolean) =>
  send<RunResult>(`/api/uploads/${encodeURIComponent(id)}/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ frame, units_mm: unitsMm }),
  })

const toBase64 = (file: File) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve((reader.result as string).split(',')[1])
    reader.onerror = () => reject(new Error(`Cannot read ${file.name}`))
    reader.readAsDataURL(file)
  })

export const uploadPictures = async (files: File[], pixelMm: number, gapMm: number) =>
  send<UploadInfo>('/api/pictures', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      images: await Promise.all(files.map(toBase64)),
      pixel_mm: pixelMm,
      gap_mm: gapMm,
    }),
  })
