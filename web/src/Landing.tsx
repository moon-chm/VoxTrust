import { useState } from 'react'
import { VoxelField } from './VoxelField'

export function Landing() {
  const [leaving, setLeaving] = useState(false)

  return (
    <main className={leaving ? 'landing leaving' : 'landing'}>
      <VoxelField leaving={leaving} onGone={() => (window.location.hash = 'viewer')} />
      <img className="brand rise" src="/lockup-white.svg" alt="VoxTrust" />
      <div className="hero">
        <h1>
          <span className="line">
            <span>Know where your 3D</span>
          </span>
          <span className="line">
            <span>reconstruction fails.</span>
          </span>
        </h1>
        <button className="primary rise" onClick={() => setLeaving(true)} disabled={leaving}>
          Open viewer
        </button>
        <a className="secondary rise" href="#results">
          Results
        </a>
        <p className="note rise">Research tool. Not a diagnostic system.</p>
      </div>
    </main>
  )
}
