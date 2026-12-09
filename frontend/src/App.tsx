import { useEffect, useRef, useState } from 'react'
import { ArrowUpRight, BookOpen, Check, Code2, Github, LoaderCircle, MessageSquareText, Sparkles } from 'lucide-react'

type Source = { id: number; file_path: string; start_line?: number; end_line?: number; code: string; score: number }
type Answer = { answer: string; sources: Source[] }
type EmbedStatus = { status: string; chunks_embedded?: number; message?: string; error?: string }
const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

async function request<T>(path: string, body?: object): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    method: body ? 'POST' : 'GET',
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`)
  return data as T
}

export default function App() {
  const [repo, setRepo] = useState('')
  const [jobId, setJobId] = useState('')
  const [status, setStatus] = useState<'idle' | 'indexing' | 'ready' | 'empty' | 'error'>('idle')
  const [progress, setProgress] = useState('')
  const [error, setError] = useState('')
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [asking, setAsking] = useState(false)
  const repoVersion = useRef(0)

  function changeRepo(value: string) {
    repoVersion.current += 1
    setRepo(value)
    setStatus('idle')
    setJobId('')
    setProgress('')
    setError('')
    setAnswer(null)
    setAsking(false)
  }

  useEffect(() => {
    if (!jobId || status !== 'indexing') return
    let active = true
    const requestedRepo = repo.trim()
    const requestedVersion = repoVersion.current
    const poll = async () => {
      try {
        const result = await request<EmbedStatus>(`/embed/${jobId}`)
        if (!active || requestedVersion !== repoVersion.current || requestedRepo !== repo.trim()) return
        if (result.status === 'done' && (result.chunks_embedded ?? 0) > 0) {
          setStatus('ready')
          setProgress(`${result.chunks_embedded} code chunks indexed`)
        } else if (result.status === 'done') {
          setStatus('empty')
          setProgress(result.message || 'No supported code chunks were found. Questions are unavailable for this repository.')
        } else if (result.status === 'failed') {
          setStatus('error')
          setError(result.error || 'Indexing failed.')
        } else {
          setProgress(result.status === 'started' ? 'Reading and indexing source files…' : 'Waiting for an indexing worker…')
        }
      } catch (e) {
        if (active && requestedVersion === repoVersion.current && requestedRepo === repo.trim()) {
          setStatus('error')
          setError(e instanceof Error ? e.message : 'Could not check indexing status.')
        }
      }
    }
    void poll()
    const timer = window.setInterval(poll, 1800)
    return () => { active = false; window.clearInterval(timer) }
  }, [jobId, status, repo])

  async function indexRepo(event: React.FormEvent) {
    event.preventDefault()
    const requestedRepo = repo.trim()
    const requestedVersion = repoVersion.current
    setError('')
    setAnswer(null)
    setProgress('Adding repository to the indexing queue…')
    try {
      const result = await request<{ job_id: string }>('/embed', { repo_url: requestedRepo })
      if (requestedVersion !== repoVersion.current || requestedRepo !== repo.trim()) return
      setJobId(result.job_id)
      setStatus('indexing')
    } catch (e) {
      if (requestedVersion === repoVersion.current && requestedRepo === repo.trim()) {
        setStatus('error')
        setError(e instanceof Error ? e.message : 'Could not start indexing.')
      }
    }
  }

  async function ask(event: React.FormEvent) {
    event.preventDefault()
    if (!question.trim()) return
    const requestedRepo = repo.trim()
    const requestedVersion = repoVersion.current
    setAsking(true)
    setError('')
    setAnswer(null)
    try {
      const result = await request<Answer>('/ask', { repo_url: requestedRepo, question: question.trim() })
      if (requestedVersion === repoVersion.current && requestedRepo === repo.trim()) setAnswer(result)
    } catch (e) {
      if (requestedVersion === repoVersion.current && requestedRepo === repo.trim()) {
        setError(e instanceof Error ? e.message : 'Could not get an answer.')
      }
    } finally {
      if (requestedVersion === repoVersion.current && requestedRepo === repo.trim()) setAsking(false)
    }
  }

  const askDescription = status === 'ready'
    ? 'Answers include source files and line numbers.'
    : status === 'empty'
      ? 'Indexing finished, but no supported code chunks were found.'
      : 'Your repository needs to be indexed first.'

  return <main className="shell">
    <header className="topbar"><a className="brand" href="#"><span className="brand-icon"><Code2 size={19}/></span>codesage<span className="brand-dot">.</span></a><div className="top-note"><span className="live-dot"/> AI codebase explorer</div><a className="github-link" href="https://github.com" target="_blank" rel="noreferrer">GitHub <ArrowUpRight size={14}/></a></header>
    <section className="hero">
      <div className="eyebrow"><Sparkles size={14}/> YOUR CODEBASE, UNDERSTOOD</div>
      <h1>Ask your code<br/><span>anything.</span></h1>
      <p className="intro">Connect a repository and get answers grounded in its actual code—with file references you can verify.</p>
    </section>
    <section className="workspace">
      <div className="panel repo-panel">
        <div className="section-heading"><div className="number">01</div><div><h2>Connect a repository</h2><p>Start with a public GitHub repository URL.</p></div></div>
        <form className="repo-form" onSubmit={indexRepo}>
          <label htmlFor="repo-url">Repository URL</label>
          <div className="input-row"><Github size={17}/><input id="repo-url" type="url" required disabled={status === 'indexing'} placeholder="https://github.com/owner/repository" value={repo} onChange={e => changeRepo(e.target.value)}/><button className="primary" disabled={status === 'indexing' || !repo.trim()}>{status === 'indexing' ? <LoaderCircle className="spin" size={16}/> : status === 'ready' ? <Check size={16}/> : null}{status === 'indexing' ? 'Indexing' : status === 'ready' ? 'Indexed' : status === 'empty' ? 'No code found' : 'Index repo'}</button></div>
        </form>
        {(progress || error) && <div className={`status-line ${error ? 'error' : status === 'ready' ? 'success' : ''}`}>{status === 'indexing' && <LoaderCircle className="spin" size={14}/ >}{status === 'ready' && <Check size={14}/ >}{error || progress}</div>}
      </div>
      <div className={`panel ask-panel ${status !== 'ready' ? 'disabled-panel' : ''}`}>
        <div className="section-heading"><div className="number">02</div><div><h2>Ask a question</h2><p>{askDescription}</p></div></div>
        <form onSubmit={ask}><label htmlFor="question">What would you like to know?</label><div className="question-box"><textarea id="question" rows={3} placeholder="How does authentication work in this project?" value={question} disabled={status !== 'ready' || asking} onChange={e => setQuestion(e.target.value)}/><div className="question-footer"><span>Answers are generated from retrieved code, not guesswork.</span><button className="ask-button" disabled={status !== 'ready' || asking || !question.trim()}>{asking ? <LoaderCircle className="spin" size={15}/> : <MessageSquareText size={15}/>} Ask CodeSage</button></div></div></form>
      </div>
      {answer && <section className="results"><div className="results-title"><div><div className="eyebrow"><Sparkles size={13}/> CODEBASE ANSWER</div><h2>Here’s what I found</h2></div><span className="source-count"><BookOpen size={14}/> {answer.sources.length} {answer.sources.length === 1 ? 'source' : 'sources'}</span></div><article className="answer-card"><div className="answer-icon"><MessageSquareText size={17}/></div><div className="answer-text">{answer.answer.split(/(\[S\d+\])/g).map((part, i) => /^\[S\d+\]$/.test(part) ? <span className="citation" key={i}>{part}</span> : <span key={i}>{part}</span>)}</div></article>{answer.sources.map(source => <article className="source-card" key={source.id}><div className="source-header"><div className="file-name"><Code2 size={14}/><span>{source.file_path}</span></div>{source.start_line && <span className="line-ref">L{source.start_line}{source.end_line && source.end_line !== source.start_line ? `–${source.end_line}` : ''}</span>}</div><pre><code>{source.code}</code></pre></article>)}</section>}
      <footer className="footer"><span>CodeSage</span><span>Answers grounded in your source code.</span></footer>
    </section>
  </main>
}
