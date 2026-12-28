import { type FormEvent, useEffect, useState } from 'react'
import { type AskReply, askQuestion, getResults } from './api'
import { degradationName } from './names'

const EXAMPLES = [
  'Which damage hurts the right ventricle most at level 3 on unseen scanners?',
  'How does motion change the Dice of the heart muscle at level 5?',
]

export function Ask() {
  const [question, setQuestion] = useState('')
  const [reply, setReply] = useState<AskReply | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [sample, setSample] = useState(false)

  useEffect(() => {
    getResults({})
      .then((found) => setSample(found.available && found.sample))
      .catch(() => {})
  }, [])

  const send = (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setReply(null)
    setError('')
    askQuestion(question.trim())
      .then(setReply)
      .catch((reason) => setError(reason.message))
      .finally(() => setBusy(false))
  }

  return (
    <div className="page narrow">
      {sample && <p className="banner">Made-up sample data. These are not results.</p>}
      <h1>Ask about the results</h1>
      <p className="lead">
        Your question and summary scores are sent to Groq. Scans and patient IDs are not.
      </p>

      <form onSubmit={send}>
        <label htmlFor="question">Question</label>
        <textarea
          id="question"
          rows={3}
          maxLength={500}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
        />
        <button className="primary" disabled={busy || !question.trim()}>
          {busy ? 'Asking...' : 'Ask'}
        </button>
      </form>

      <ul className="examples">
        {EXAMPLES.map((text) => (
          <li key={text}>
            <button onClick={() => setQuestion(text)}>{text}</button>
          </li>
        ))}
      </ul>

      {error && <p className="banner error" role="alert">{error}</p>}

      {reply && (
        <section aria-live="polite">
          <p className="answer">{reply.answer}</p>
          {reply.warnings.map((w) => (
            <p key={w} className="banner">Check this answer: {w}</p>
          ))}
          {reply.sources.length > 0 && (
            <div className="scroll">
              <h2>Numbers looked up</h2>
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Damage</th>
                    <th>Level</th>
                    <th>Measure</th>
                    <th>Structure</th>
                    <th>Result</th>
                    <th>Patients</th>
                  </tr>
                </thead>
                <tbody>
                  {reply.sources.map((s) => (
                    <tr key={s.run_id}>
                      <td className="muted">{s.run_id}</td>
                      <td>{degradationName(s.degradation)}</td>
                      <td>{s.level}</td>
                      <td>{s.metric}</td>
                      <td>{s.structure}</td>
                      <td>{s.change ? `${s.mean} change from original` : s.mean}</td>
                      <td>{s.patients}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  )
}
