import type { ReactNode } from 'react'

export type Page = 'upload' | 'viewer' | 'results' | 'ask'

const PAGES: { id: Page; name: string }[] = [
  { id: 'upload', name: 'Upload' },
  { id: 'viewer', name: 'Viewer' },
  { id: 'results', name: 'Results' },
  { id: 'ask', name: 'Ask' },
]

export function Shell({ page, children }: { page: Page; children: ReactNode }) {
  return (
    <main className="app">
      <header>
        <a href="#" aria-label="Start page">
          <img src="/lockup-white.svg" alt="VoxTrust" />
        </a>
        <nav>
          {PAGES.map((p) => (
            <a key={p.id} href={`#${p.id}`} aria-current={p.id === page ? 'page' : undefined}>
              {p.name}
            </a>
          ))}
        </nav>
        <span className="disclaimer">Research use only. Not for diagnosis.</span>
      </header>
      {children}
    </main>
  )
}
