import { useEffect, useState } from 'react'
import { Ask } from './Ask'
import { Landing } from './Landing'
import { Results } from './Results'
import { type Page, Shell } from './Shell'
import { Viewer } from './Viewer'

const currentPage = (): Page | null => {
  const name = window.location.hash.slice(1)
  return name === 'viewer' || name === 'results' || name === 'ask' ? name : null
}

export function App() {
  const [page, setPage] = useState(currentPage)

  useEffect(() => {
    const onHash = () => setPage(currentPage())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  if (!page) return <Landing />
  return (
    <Shell page={page}>
      {page === 'viewer' && <Viewer />}
      {page === 'results' && <Results />}
      {page === 'ask' && <Ask />}
    </Shell>
  )
}
