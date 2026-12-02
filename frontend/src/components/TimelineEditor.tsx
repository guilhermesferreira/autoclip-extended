import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from 'react'
import { api, formatDuration, formatTimecode, type ExportRecord, type ManualClipDraft, type TimelineClip } from '../api'
import { ErrorNote } from './ErrorNote'

type Draft = { start: string; end: string; title: string; score: string }
type Edge = 'start' | 'end'

function secondsField(value: number) {
  return value.toFixed(2)
}

function readSeconds(value: string, original?: number) {
  const seconds = Number(value)
  // Display rounding alone must not trim an existing clip.
  return original !== undefined && seconds === Number(secondsField(original)) ? original : seconds
}

function draftOf(clip: TimelineClip): Draft {
  return { start: secondsField(clip.start_s), end: secondsField(clip.end_s), title: clip.title, score: String(clip.manual_score ?? '') }
}

function newDraft(time: number, duration: number): Draft {
  const start = Math.min(time, Math.max(0, duration - .01))
  return { start: secondsField(start), end: secondsField(Math.min(duration, start + 20)), title: '', score: '' }
}

export function TimelineEditor({ jobId, duration, onChanged, onBusy }: {
  jobId: string
  duration: number
  onChanged: () => void
  onBusy: (busy: boolean) => void
}) {
  const [clips, setClips] = useState<TimelineClip[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [checked, setChecked] = useState<Set<string>>(new Set())
  const [draft, setDraft] = useState(() => newDraft(0, duration))
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState('')
  const [error, setError] = useState<Error | null>(null)
  const [files, setFiles] = useState<ExportRecord[]>([])
  const [zoom, setZoom] = useState(1)
  const [hideAutomatic, setHideAutomatic] = useState(false)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(false)
  const [fallbackStart, setFallbackStart] = useState<number | null>(null)
  const [mediaError, setMediaError] = useState(false)
  const video = useRef<HTMLVideoElement>(null)
  const track = useRef<HTMLDivElement>(null)
  const trackViewport = useRef<HTMLDivElement>(null)
  const cursor = useRef(0)
  const seekTarget = useRef(0)
  const resumeWindow = useRef(false)
  const saving = useRef(false)

  const refresh = useCallback(async () => setClips(await api.timeline(jobId)), [jobId])
  useEffect(() => { void refresh().catch(setError) }, [refresh])
  useEffect(() => {
    let active = true
    setFiles([])
    if (selectedId) void api.getClip(selectedId).then(result => {
      if (active) setFiles(result.exports)
    }).catch(error => { if (active) setError(error) })
    return () => { active = false }
  }, [selectedId])

  const current = clips.find(clip => clip.id === selectedId)
  const visibleClips = hideAutomatic ? clips.filter(clip => clip.manually_created) : clips
  const exportable = clips.filter(clip => clip.status !== 'discarded')
  const end = readSeconds(draft.end, current?.end_s)
  const range = {
    start: readSeconds(draft.start, current?.start_s),
    end: end === Number(secondsField(duration)) ? Math.min(end, duration) : end,
  }
  const valid = draft.start !== '' && draft.end !== '' && range.start >= 0 && range.end <= duration
    && range.end > range.start
  const score = draft.score.trim() === '' ? null : Number(draft.score)
  const validScore = score === null || Number.isInteger(score) && score >= 0 && score <= 100
  const percent = (second: number) => `${100 * Math.max(0, Math.min(duration, second)) / duration}%`
  const fallbackEnd = fallbackStart === null ? 0 : Math.min(Math.ceil(duration), fallbackStart + 60)
  const source = fallbackStart === null ? api.originalMediaUrl(jobId)
    : api.mediaUrl(jobId, { start: fallbackStart, end: fallbackEnd })

  useLayoutEffect(() => {
    const viewport = trackViewport.current
    if (viewport && track.current) {
      viewport.scrollLeft = track.current.clientWidth * cursor.current / duration - viewport.clientWidth / 2
    }
  }, [zoom, duration])

  const updateTime = (second: number) => {
    cursor.current = second
    setTime(second)
  }

  const seek = (second: number) => {
    const target = Math.max(0, Math.min(duration, second))
    seekTarget.current = target
    setMediaError(false)
    updateTime(target)
    if (fallbackStart !== null && (target < fallbackStart || (target >= fallbackEnd && target < duration))) {
      resumeWindow.current = false
      setFallbackStart(Math.floor(target / 60) * 60)
    } else if (video.current) {
      video.current.currentTime = target - (fallbackStart ?? 0)
    }
  }

  const select = (clip: TimelineClip) => {
    setSelectedId(clip.id)
    setDraft(draftOf(clip))
    seek(clip.start_s)
  }

  const mark = (edge: Edge, second: number) => {
    const clamped = edge === 'start'
      ? Math.min(second, Math.max(0, range.end - .01))
      : Math.max(second, Math.min(duration, range.start + .01))
    setDraft(value => ({ ...value, [edge]: secondsField(Math.min(duration, clamped)) }))
  }

  const markAtCursor = (edge: Edge) => {
    if (edge === 'start' && (!valid || time >= range.end)) {
      const { start, end } = newDraft(time, duration)
      setDraft(value => ({ ...value, start, end }))
    } else if (edge === 'end' && (!valid || time <= range.start)) {
      const end = Math.min(duration, Math.max(.01, time))
      setDraft(value => ({ ...value, start: secondsField(Math.max(0, end - 20)), end: secondsField(end) }))
    } else {
      mark(edge, time)
    }
  }

  const fromPointer = (clientX: number) => {
    const bounds = track.current?.getBoundingClientRect()
    return bounds ? Math.max(0, Math.min(duration, duration * (clientX - bounds.left) / bounds.width)) : 0
  }

  const dragEdge = (event: PointerEvent<HTMLButtonElement>, edge: Edge) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) mark(edge, fromPointer(event.clientX))
  }

  const withBusy = async (work: () => Promise<void>) => {
    if (saving.current) return
    saving.current = true
    setBusy(true)
    onBusy(true)
    setError(null)
    try {
      await work()
    } catch (error) {
      setError(error as Error)
    } finally {
      setBusy(false)
      onBusy(false)
      saving.current = false
    }
  }

  const save = () => withBusy(async () => {
    if (!valid || !validScore || !draft.title.trim()) return
    const patch: ManualClipDraft = {
      start_s: range.start, end_s: range.end, title: draft.title.trim(), manual_score: score,
    }
    const updated = current
      ? await api.patchClip(current.id, { title: patch.title, manual_score: patch.manual_score,
          ...(current.start_s !== range.start || current.end_s !== range.end ? patch : {}) })
      : await api.createManualClip(jobId, patch)
    await refresh()
    setSelectedId(updated.id)
    onChanged()
    setProgress(current ? 'Corte atualizado.' : 'Corte criado.')
  })

  const exportIds = (ids: string[]) => withBusy(async () => {
    let completed = 0
    const failed: string[] = []
    for (const id of ids) {
      setProgress(`Exportando ${completed + failed.length + 1} de ${ids.length}…`)
      try {
        const clip = await api.getClip(id)
        if (clip.status === 'discarded') throw new Error('Corte descartado.')
        if (clip.status === 'candidate') await api.patchClip(id, { status: 'kept' })
        const output = await api.exportClip(id, clip.ratio, clip.caption_style, true)
        if (id === selectedId) setFiles(previous => [output, ...previous])
        completed += 1
      } catch (error) {
        failed.push(`${clips.find(clip => clip.id === id)?.title || id}: ${(error as Error).message}`)
      }
    }
    await refresh()
    onChanged()
    setProgress(`${completed} de ${ids.length} cortes exportados.`)
    if (failed.length) throw new Error(failed.join('\n'))
  })

  return (
    <section className="mt-6 space-y-5" aria-label="Editor da linha do tempo" aria-busy={busy}>
      {error && <ErrorNote error={error} onDismiss={() => setError(null)} />}
      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(17rem,1fr)]">
        <div className="min-w-0">
          <video ref={video} src={source} muted={muted} playsInline preload="metadata" aria-label="Vídeo original"
            className="aspect-video max-h-[48vh] w-full bg-black object-contain"
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onLoadedMetadata={event => {
              const element = event.currentTarget
              element.currentTime = seekTarget.current - (fallbackStart ?? 0)
              if (resumeWindow.current) {
                resumeWindow.current = false
                void element.play().catch(() => {})
              }
            }}
            onTimeUpdate={event => updateTime(Math.min(duration, event.currentTarget.currentTime + (fallbackStart ?? 0)))}
            onError={() => {
              if (fallbackStart === null) setFallbackStart(Math.min(Math.floor(cursor.current / 60) * 60, Math.max(0, Math.ceil(duration / 60) * 60 - 60)))
              else setMediaError(true)
            }}
            onEnded={() => {
              if (fallbackStart !== null && fallbackEnd < duration) {
                resumeWindow.current = true
                seekTarget.current = fallbackEnd
                setFallbackStart(fallbackEnd)
              }
            }}
          />
          {mediaError && <p className="mt-2 text-sm text-ink-300">Não foi possível carregar a prévia deste trecho.</p>}
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button type="button" className="btn" onClick={() => {
              const player = video.current
              if (player?.paused) void player.play().catch(() => setMediaError(true))
              else player?.pause()
            }}>{playing ? 'Pausar' : 'Reproduzir'}</button>
            <button type="button" className="btn" aria-pressed={muted} onClick={() => setMuted(value => !value)}>
              {muted ? 'Ativar áudio' : 'Silenciar'}
            </button>
            <span className="numeric mr-auto text-sm">{formatTimecode(time)} / {formatTimecode(duration)}</span>
            <button className="btn" disabled={busy} onClick={() => markAtCursor('start')}>Marcar início</button>
            <button className="btn" disabled={busy} onClick={() => markAtCursor('end')}>Marcar fim</button>
            <button className="btn" disabled={busy} onClick={() => { setSelectedId(null); setDraft(newDraft(time, duration)) }}>
              Novo corte aqui
            </button>
          </div>
        </div>
        <form className="space-y-3 border border-ink-800 p-4" onSubmit={event => { event.preventDefault(); void save() }}>
          <h2 className="text-lg font-medium">{current ? 'Editar corte' : 'Criar corte manual'}</h2>
          {current && <p className="text-xs text-ink-400">{current.manually_created ? 'Criação manual'
            : current.editorial_score === null ? 'Sem nota da IA' : `Nota da IA: ${current.editorial_score}`}</p>}
          <label className="block text-sm">Nome do corte
            <input className="input mt-1 w-full" disabled={busy} required maxLength={160} value={draft.title}
              onChange={event => setDraft(value => ({ ...value, title: event.target.value }))} />
          </label>
          <div className="grid grid-cols-2 gap-2">
            {(['start', 'end'] as const).map(edge => (
              <label key={edge} className="text-sm">{edge === 'start' ? 'Início em segundos' : 'Fim em segundos'}
                <input className="input mt-1 w-full" disabled={busy} required type="number" step={0.01} min={0}
                  max={secondsField(duration)} value={draft[edge]}
                  onChange={event => setDraft(value => ({ ...value, [edge]: event.target.value }))}
                  onBlur={event => {
                    const seconds = event.currentTarget.valueAsNumber
                    if (Number.isFinite(seconds)) setDraft(value => ({ ...value, [edge]: secondsField(seconds) }))
                  }} />
              </label>
            ))}
          </div>
          <label className="block text-sm">Minha nota (0–100)
            <input className="input mt-1 w-full" disabled={busy} type="number" min={0} max={100} step={1}
              value={draft.score} onChange={event => setDraft(value => ({ ...value, score: event.target.value }))} />
          </label>
          <div className="flex flex-wrap gap-2">
            <button className="btn btn-primary" disabled={busy || !valid || !validScore || !draft.title.trim()}>
              {current ? 'Salvar edição' : 'Criar corte'}
            </button>
            {current && <button type="button" className="btn" disabled={busy || current.status === 'discarded'}
              onClick={() => void exportIds([current.id])}>Exportar corte salvo</button>}
          </div>
          {files[0] && <a className="btn" href={files[0].download_url}>Baixar último MP4</a>}
        </form>
      </div>

      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-medium">
            {hideAutomatic ? `${visibleClips.length} de ${clips.length} cortes visíveis` : `${clips.length} cortes no vídeo original`}
          </h2>
          <div className="flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={hideAutomatic}
                onChange={event => setHideAutomatic(event.target.checked)} />
              Ocultar cortes automáticos
            </label>
            <label className="text-sm">Zoom da linha do tempo{' '}
              <select className="input" value={zoom} onChange={event => setZoom(Number(event.target.value))}>
                {[1, 2, 4, 8, 16, 32].map(multiplier => <option key={multiplier} value={multiplier}>{multiplier}×</option>)}
              </select>
            </label>
          </div>
        </div>
        <div ref={trackViewport} className="max-h-64 overflow-auto border border-ink-800">
          <div ref={track} className="relative h-[68px] min-w-[28rem]" style={{ width: `${100 * zoom}%` }}>
            <button type="button" aria-label="Posicionar vídeo na linha do tempo" className="absolute inset-x-0 top-0 h-7 cursor-crosshair border-b border-ink-800 bg-ink-850"
              onClick={event => seek(event.detail ? fromPointer(event.clientX) : range.start || 0)}>
              {Array.from({ length: 5 * zoom + 1 }, (_, i) => i / (5 * zoom)).map(fraction => (
                <span aria-hidden="true" key={fraction} style={{ left: `${fraction * 100}%` }}
                  className={`pointer-events-none absolute top-1 border-l border-ink-600 px-1 text-[10px] text-ink-300
                    ${fraction === 1 ? '-translate-x-full' : ''}`}>
                  {formatDuration(fraction * duration)}
                </span>
              ))}
            </button>
            {valid && (!hideAutomatic || !current || current.manually_created) && <div className="pointer-events-none absolute top-[34px] z-20 h-7 min-w-px rounded border-2 border-sodium-500 bg-sodium-500/15"
              style={{ left: percent(range.start), width: percent(range.end - range.start) }}>
              {(['start', 'end'] as const).map(edge => (
                <button key={edge} type="button" tabIndex={-1} disabled={busy}
                  aria-label={edge === 'start' ? 'Arrastar início' : 'Arrastar fim'}
                  className={`pointer-events-auto absolute -top-0.5 h-7 w-2.5 touch-none rounded bg-sodium-500 cursor-ew-resize
                    ${edge === 'start' ? 'left-0 -translate-x-1/2' : 'right-0 translate-x-1/2'}`}
                  onPointerDown={event => event.currentTarget.setPointerCapture(event.pointerId)}
                  onPointerMove={event => dragEdge(event, edge)} />
              ))}
            </div>}
            {visibleClips.map(clip => (
              <button key={clip.id} type="button" title={clip.title} aria-pressed={clip.id === selectedId} disabled={busy}
                className={`absolute top-[34px] h-7 min-w-[8px] truncate rounded border px-1 text-left text-[11px] hover:z-10 focus-visible:z-10
                  ${clip.id === selectedId ? 'z-10 border-sodium-500 bg-ink-850 text-ink-100'
                    : clip.status === 'discarded' ? 'border-ink-800 bg-ink-900 text-ink-500'
                    : 'border-ink-600 bg-ink-800 text-ink-100 hover:border-sodium-500'}`}
                style={{ left: percent(clip.start_s), width: percent(clip.end_s - clip.start_s) }}
                onClick={() => select(clip)}>{clip.title}</button>
            ))}
            <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 z-30 w-px bg-sodium-500"
              style={{ left: percent(time) }} />
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button className="btn" disabled={busy || !exportable.length} onClick={() => setChecked(
          checked.size === exportable.length ? new Set() : new Set(exportable.map(clip => clip.id)))}>
          {checked.size && checked.size === exportable.length ? 'Limpar seleção' : 'Selecionar todos'}
        </button>
        <button className="btn btn-primary" disabled={busy || !checked.size}
          onClick={() => void exportIds(exportable.filter(clip => checked.has(clip.id)).map(clip => clip.id))}>
          Exportar selecionados ({checked.size})
        </button>
        {clips.some(clip => clip.has_export) && (
          <a className="btn" href={api.exportArchiveUrl(jobId)}>Baixar ZIP dos exportados</a>
        )}
        <span className="text-sm text-ink-300" role="status">{progress}</span>
      </div>
      <details className="border-t border-ink-800 py-2">
        <summary className="cursor-pointer text-sm text-ink-300">Lista de cortes e seleção para exportar</summary>
        <ul className="mt-2 max-h-64 divide-y divide-ink-800 overflow-y-auto">
        {clips.map(clip => (
          <li key={clip.id} className="flex items-center gap-3 py-2 text-sm">
            <input type="checkbox" aria-label={`Selecionar ${clip.title} para exportar`} checked={checked.has(clip.id)}
              disabled={busy || clip.status === 'discarded'} onChange={event => {
                const enabled = event.target.checked
                setChecked(previous => {
                  const next = new Set(previous)
                  if (enabled) next.add(clip.id)
                  else next.delete(clip.id)
                  return next
                })
              }} />
            <button type="button" className="min-w-0 flex-1 truncate text-left hover:text-sodium-500"
              aria-current={clip.id === selectedId} disabled={busy} onClick={() => select(clip)}>{clip.title}</button>
            <span className="numeric text-xs text-ink-400">{formatTimecode(clip.start_s)} – {formatTimecode(clip.end_s)}</span>
            {clip.manual_score !== null && <span className="numeric text-xs text-ink-300">Minha nota {clip.manual_score}</span>}
          </li>
        ))}
        </ul>
      </details>
    </section>
  )
}
