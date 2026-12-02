import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'

import {
  api,
  formatBytes,
  formatDuration,
  type AppearancePosition,
  type AppearanceSettings,
  type CaptionStyle,
  type Clip,
  type ClipAppearance,
  type CropPath,
  type Job,
  type Word,
} from '../api'
import { CaptionEditor } from '../components/CaptionEditor'
import { ClipPlayer } from '../components/ClipPlayer'
import { ErrorNote } from '../components/ErrorNote'
import { TrimBar } from '../components/TrimBar'
import { TimelineEditor } from '../components/TimelineEditor'

const RATIOS = ['9:16', '1:1', '16:9'] as const
const PAGE_SIZE = 30
const POSITIONS: Array<[AppearancePosition, string]> = [
  ['top-left', 'Superior esquerdo'], ['top-center', 'Superior central'], ['top-right', 'Superior direito'],
  ['middle-left', 'Meio esquerdo'], ['middle-center', 'Centro'], ['middle-right', 'Meio direito'],
  ['bottom-left', 'Inferior esquerdo'], ['bottom-center', 'Inferior central'], ['bottom-right', 'Inferior direito'],
]

type AppearanceDraft = ClipAppearance & { clipId: string; dirty: boolean; watermarkVersion: number }

export function Review() {
  const { jobId } = useParams()
  const [job, setJob] = useState<Job | null>(null)
  const [clips, setClips] = useState<Clip[]>([])
  const [styles, setStyles] = useState<CaptionStyle[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [words, setWords] = useState<Word[]>([])
  const [cropPath, setCropPath] = useState<CropPath | null>(null)
  const [wordsDirty, setWordsDirty] = useState(false)
  const [savingWords, setSavingWords] = useState(false)
  const [exporting, setExporting] = useState<Set<string>>(new Set())
  const [error, setError] = useState<Error | null>(null)
  const [fullFrame, setFullFrame] = useState(false)
  const [reviewing, setReviewing] = useState(false)
  const [filter, setFilter] = useState<'all' | 'approved' | 'pending'>('all')
  const [sortByScore, setSortByScore] = useState(false)
  const [offset, setOffset] = useState(0)
  const [stats, setStats] = useState({ total: 0, matched: 0, kept: 0, pending: 0 })
  const [reload, setReload] = useState(0)
  const [appearance, setAppearance] = useState<AppearanceDraft | null>(null)
  const [savingAppearance, setSavingAppearance] = useState(false)
  const [timelineMode, setTimelineMode] = useState(false)
  const [timelineBusy, setTimelineBusy] = useState(false)

  useEffect(() => {
    if (!jobId) return
    void Promise.all([api.getJob(jobId), api.captionStyles()])
      .then(([loadedJob, loadedStyles]) => {
        setJob(loadedJob)
        setStyles(loadedStyles)
      })
      .catch((err) => setError(err as Error))
  }, [jobId])

  useEffect(() => {
    if (!jobId) return
    let active = true
    void api.clipPage(jobId, offset, filter, sortByScore ? 'score' : 'rank')
      .then(({ items, ...counts }) => {
        if (!active) return
        setClips(items)
        setStats(counts)
        setSelectedId(current => items.some(clip => clip.id === current) ? current : items[0]?.id ?? null)
        if (offset && offset >= counts.matched) {
          setOffset(Math.max(0, Math.floor((counts.matched - 1) / PAGE_SIZE) * PAGE_SIZE))
        }
      })
      .catch((err) => { if (active) setError(err as Error) })
    return () => { active = false }
  }, [jobId, offset, filter, sortByScore, reload])

  const selected = useMemo(
    () => clips.find((clip) => clip.id === selectedId) ?? clips[0] ?? null,
    [clips, selectedId],
  )
  const selectedAppearance = appearance?.clipId === selected?.id ? appearance : null

  useEffect(() => {
    if (!selected || timelineMode) return
    const clipId = selected.id
    let active = true
    setAppearance(null)
    void api.getAppearance(clipId)
      .then(value => {
        if (active) setAppearance({ ...value, clipId, dirty: false, watermarkVersion: 0 })
      })
      .catch(err => { if (active) setError(err as Error) })
    return () => { active = false }
  }, [selected?.id, timelineMode])
  const previewStart = selected ? Math.floor(selected.start_s / 30) * 30 : 0
  const previewEnd = selected ? Math.ceil(selected.end_s / 30) * 30 : 0
  const previewWindow = job?.source?.has_video && previewEnd > previewStart && previewEnd - previewStart <= 300
    ? { start: previewStart, end: previewEnd }
    : undefined

  useEffect(() => {
    if (!selected || timelineMode) return
    let active = true
    setWordsDirty(false)
    setWords([])
    setCropPath(null)
    void api.getClipWords(selected.id)
      .then(result => { if (active) setWords(result) })
      .catch(() => { if (active) setWords([]) })
    void api.getCropPath(selected.id)
      .then(result => { if (active) setCropPath(result) })
      .catch(() => { if (active) setCropPath(null) })
    return () => { active = false }
  }, [selected?.id, selected?.start_s, selected?.end_s, selected?.ratio, timelineMode])

  const patchClip = useCallback((updated: Clip) => {
    setClips((current) => current.map((clip) => (clip.id === updated.id ? updated : clip)))
  }, [])

  const setStatus = async (clip: Clip, status: Clip['status']) => {
    try {
      patchClip(await api.patchClip(clip.id, { status }))
      setReload(current => current + 1)
    } catch (err) {
      setError(err as Error)
    }
  }

  const commitTrim = async (start: number, end: number) => {
    if (!selected) return
    try {
      patchClip(await api.patchClip(selected.id, { start_s: start, end_s: end }))
      setWords(await api.getClipWords(selected.id))
      setCropPath(null)
    } catch (err) {
      setError(err as Error)
    }
  }

  const saveWords = async () => {
    if (!selected) return
    setSavingWords(true)
    try {
      patchClip(await api.patchCaptions(selected.id, { words }))
      setWordsDirty(false)
    } catch (err) {
      setError(err as Error)
    } finally {
      setSavingWords(false)
    }
  }

  const setStyle = async (clip: Clip, styleKey: string) => {
    try {
      patchClip(await api.patchCaptions(clip.id, { caption_style: styleKey }))
    } catch (err) {
      setError(err as Error)
    }
  }

  const setRatio = async (clip: Clip, ratio: string) => {
    try {
      patchClip(await api.patchCaptions(clip.id, { ratio }))
    } catch (err) {
      setError(err as Error)
    }
  }

  const editAppearance = (changes: Partial<AppearanceSettings>) =>
    setAppearance(current => current ? { ...current, ...changes, dirty: true } : current)

  const saveAppearance = async (draft: AppearanceDraft) => {
    const updated = await api.saveAppearance(draft.clipId, {
      caption_scale: draft.caption_scale, overlay_text: draft.overlay_text,
      captions_enabled: draft.captions_enabled, overlay_position: draft.overlay_position,
      watermark_position: draft.watermark_position,
      overlay_style: draft.overlay_style, overlay_opacity: draft.overlay_opacity,
      watermark_opacity: draft.watermark_opacity,
      overlay_scale: draft.overlay_scale,
      watermark_scale: draft.watermark_scale,
      overlay_xy: draft.overlay_xy, watermark_xy: draft.watermark_xy,
      caption_xy: draft.caption_xy, caption_color: draft.caption_color, overlay_color: draft.overlay_color,
    })
    setAppearance(current => current?.clipId === draft.clipId
      ? { ...current, ...updated, dirty: false } : current)
  }

  const changeWatermark = async (clipId: string, file?: File) => {
    setSavingAppearance(true)
    try {
      const result = await (file ? api.uploadWatermark(clipId, file) : api.removeWatermark(clipId))
      setAppearance(current => current?.clipId === clipId ? {
        ...current, has_watermark: result.has_watermark, watermarkVersion: current.watermarkVersion + 1,
      } : current)
    } catch (err) {
      setError(err as Error)
    } finally {
      setSavingAppearance(false)
    }
  }

  const exportClip = async (clip: Clip) => {
    setExporting((current) => new Set(current).add(clip.id))
    setError(null)
    try {
      if (appearance?.clipId === clip.id && appearance.dirty) await saveAppearance(appearance)
      await api.exportClip(clip.id, clip.ratio, clip.caption_style, true, fullFrame ? 'full' : 'auto')
      patchClip(await api.getClip(clip.id))
      setReload(current => current + 1)
    } catch (err) {
      setError(err as Error)
    } finally {
      setExporting((current) => {
        const next = new Set(current)
        next.delete(clip.id)
        return next
      })
    }
  }

  const exportKept = async () => {
    if (!jobId) return
    try {
      for (let start = Math.floor((stats.kept - 1) / PAGE_SIZE) * PAGE_SIZE; start >= 0; start -= PAGE_SIZE) {
        const page = await api.clipPage(jobId, start, 'kept', 'rank')
        for (const clip of page.items) await exportClip(clip)
      }
    } catch (err) {
      setError(err as Error)
    }
  }

  const recheck = async () => {
    if (!jobId) return
    setReviewing(true)
    try {
      await api.reevaluate(jobId)
      setReload(current => current + 1)
    } catch (error) {
      setError(error as Error)
    } finally {
      setReviewing(false)
    }
  }
  const pendingCount = stats.pending
  const activeStyle = styles.find((style) => style.key === selected?.caption_style)

  if (error && clips.length === 0 && !timelineMode) {
    return (
      <div className="max-w-3xl pt-24">
        <ErrorNote error={error} />
      </div>
    )
  }

  if (!job) return <p className="pt-24 text-sm text-ink-500">Loading…</p>
  const canEditTimeline = Boolean(job.source?.has_video && job.source.duration_s > 0 && job.status === 'done')

  return (
    <div className="pt-10">
      <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-ink-800 pb-5">
        <div className="min-w-0">
          <Link to="/" className="eyebrow transition-colors hover:text-sodium-500">
            ← All jobs
          </Link>
          <h1 className="mt-2 max-w-2xl truncate font-display text-[clamp(1.5rem,3vw,2.25rem)] leading-tight text-ink-100">
            {job.source?.title || 'Untitled'}
          </h1>
        </div>

        <div className="flex items-baseline gap-6">
          <span className="numeric text-xs text-ink-500">
            {stats.total} clips · {stats.kept} kept
          </span>
          {!timelineMode && <button onClick={recheck} className="btn" disabled={reviewing}>
            {reviewing ? 'Reavaliando…' : 'Reavaliar candidatos'}
          </button>}
          {!timelineMode && <button onClick={exportKept} disabled={stats.kept === 0 || exporting.size > 0 || savingAppearance} className="btn btn-primary">
            Export kept
          </button>}
        </div>
      </div>

      {error && (
        <div className="mt-6 max-w-3xl">
          <ErrorNote error={error} onDismiss={() => setError(null)} />
        </div>
      )}

      {canEditTimeline && (
        <div className="mt-4 flex gap-2" aria-label="Visualização da revisão">
          <button className={`btn ${!timelineMode ? 'btn-primary' : ''}`} aria-pressed={!timelineMode}
            disabled={timelineBusy} onClick={() => setTimelineMode(false)}>Candidatos</button>
          <button className={`btn ${timelineMode ? 'btn-primary' : ''}`} aria-pressed={timelineMode}
            disabled={exporting.size > 0 || savingAppearance} onClick={() => setTimelineMode(true)}>Linha do tempo</button>
        </div>
      )}

      {!timelineMode && pendingCount > 0 && (
        <p role="status" className="mt-6 text-sm text-ink-300">
          {pendingCount} trecho(s) para revisão. Use Manter nos cortes que quiser exportar.
        </p>
      )}

      {canEditTimeline && timelineMode && job.source ? (
        <TimelineEditor key={job.id} jobId={job.id} duration={job.source.duration_s}
          onChanged={() => setReload(count => count + 1)} onBusy={setTimelineBusy} />
      ) : stats.total === 0 ? (
        <EmptyState message={job.status === 'done' ? job.error : null} />
      ) : (
        <div className="mt-8 grid gap-x-10 gap-y-10 lg:grid-cols-[minmax(0,20rem)_minmax(0,26rem)_minmax(0,1fr)]">
          {/* Ranked list */}
          <section className="lg:max-h-[76vh] lg:overflow-y-auto lg:pr-1">
            <p className="eyebrow border-b border-ink-800 pb-2">Ranked</p>
            <ul>
              <li className="mb-3 flex flex-wrap items-center gap-2 text-sm">
                <select className="input" value={filter} onChange={event => {
                  setFilter(event.target.value as typeof filter)
                  setOffset(0)
                }}>
                  <option value="all">Todos</option><option value="approved">Recomendados</option>
                  <option value="pending">Em revisão</option>
                </select>
                <label><input type="checkbox" checked={sortByScore} onChange={event => {
                  setSortByScore(event.target.checked)
                  setOffset(0)
                }} /> Ordenar por score</label>
              </li>
              {clips.map((clip, index) => (
                <li key={clip.id}>
                  <ClipRow
                    clip={clip}
                    showThumbnail={Boolean(job.source?.has_video)}
                    index={offset + index}
                    selected={clip.id === selectedId}
                    onSelect={() => setSelectedId(clip.id)}
                    onKeep={() =>
                      setStatus(clip, clip.status === 'kept' ? 'candidate' : 'kept')
                    }
                    onDiscard={() =>
                      setStatus(clip, clip.status === 'discarded' ? 'candidate' : 'discarded')
                    }
                  />
                </li>
              ))}
            </ul>
            {stats.matched === 0 && <p>Nenhum corte neste filtro.</p>}
            {stats.matched > PAGE_SIZE && (
              <div className="mt-3 flex items-center justify-between gap-2 text-xs">
                <button className="btn" disabled={offset === 0} onClick={() => setOffset(offset - PAGE_SIZE)}>Anterior</button>
                <span>{offset + 1}–{Math.min(offset + PAGE_SIZE, stats.matched)} de {stats.matched}</span>
                <button className="btn" disabled={offset + PAGE_SIZE >= stats.matched} onClick={() => setOffset(offset + PAGE_SIZE)}>Próxima</button>
              </div>
            )}
          </section>

          {/* Player + trim */}
          <section className="space-y-8">
            {selected && jobId && (
              <>
                <label className="text-sm"><input type="checkbox" checked={fullFrame}
                  onChange={event => setFullFrame(event.target.checked)} /> Preservar o quadro inteiro</label>
                <ClipPlayer
                  selectionKey={selected.id}
                  fullFrame={fullFrame}
                  src={api.originalMediaUrl(jobId)}
                  compatibleSrc={job.source?.has_video ? api.mediaUrl(jobId, previewWindow) : undefined}
                  mediaOffset={previewWindow?.start}
                  startS={selected.start_s}
                  endS={selected.end_s}
                  words={words}
                  style={activeStyle}
                  ratio={selected.ratio}
                  cropPath={cropPath}
                  captionScale={selectedAppearance?.caption_scale}
                  captionsEnabled={selectedAppearance?.captions_enabled}
                  captionPoint={selectedAppearance?.caption_xy}
                  captionColor={selectedAppearance?.caption_color}
                  onMoveCaptions={selectedAppearance && !savingAppearance && !exporting.has(selected.id)
                    ? point => editAppearance({ caption_xy: point }) : undefined}
                  overlayText={selectedAppearance?.overlay_text}
                  overlayPosition={selectedAppearance?.overlay_position}
                  overlayPoint={selectedAppearance?.overlay_xy}
                  onMoveOverlay={selectedAppearance && !savingAppearance && !exporting.has(selected.id)
                    ? point => editAppearance({ overlay_position: 'custom', overlay_xy: point }) : undefined}
                  overlayStyle={styles.find(style => style.key === selectedAppearance?.overlay_style)}
                  overlayColor={selectedAppearance?.overlay_color}
                  overlayOpacity={selectedAppearance?.overlay_opacity}
                  overlayScale={selectedAppearance?.overlay_scale}
                  watermarkUrl={selectedAppearance?.has_watermark
                    ? `/api/clips/${selected.id}/watermark?v=${selectedAppearance.watermarkVersion}` : undefined}
                  watermarkPosition={selectedAppearance?.watermark_position}
                  watermarkPoint={selectedAppearance?.watermark_xy}
                  onMoveWatermark={selectedAppearance && !savingAppearance && !exporting.has(selected.id)
                    ? point => editAppearance({ watermark_position: 'custom', watermark_xy: point }) : undefined}
                  watermarkOpacity={selectedAppearance?.watermark_opacity}
                  watermarkScale={selectedAppearance?.watermark_scale}
                />
                <ClipTitleEditor key={`title-${selected.id}`} clip={selected} onSaved={patchClip} />
                <TrimBar
                  words={words}
                  startS={selected.start_s}
                  endS={selected.end_s}
                  originalStart={selected.start_s}
                  originalEnd={selected.end_s}
                  onCommit={commitTrim}
                />
              </>
            )}
          </section>

          {/* Editor + style */}
          <section className="space-y-10">
            {selected && (
              <>
                <div>
                  <p className="eyebrow">Why this clip</p>
                  <p className="mt-2 max-w-prose text-[0.9375rem] leading-relaxed text-ink-300">
                    {selected.reason || 'No rationale returned for this clip.'}
                  </p>
                  {selected.hook && (
                    <p className="mt-3 border-l-2 border-ink-700 pl-3 font-display text-lg italic text-ink-200">
                      “{selected.hook}”
                    </p>
                  )}
                </div>

                <CaptionEditor
                  words={words}
                  onChange={(next) => {
                    setWords(next)
                    setWordsDirty(true)
                  }}
                  onSave={saveWords}
                  saving={savingWords}
                  dirty={wordsDirty}
                />

                {selectedAppearance && (
                  <fieldset className="min-w-0 space-y-4" disabled={savingAppearance || exporting.has(selected.id)}>
                    <fieldset className="min-w-0 space-y-3 border-t border-ink-700 pt-3">
                      <legend className="eyebrow pr-3">Legendas</legend>
                      <label className="flex items-center gap-2 text-sm">
                        <input type="checkbox" checked={selectedAppearance.captions_enabled}
                          onChange={event => editAppearance({ captions_enabled: event.target.checked })} />
                        Mostrar legendas automáticas
                      </label>
                      <AppearanceSlider label="Tamanho das legendas" min={10} max={160} step={5}
                        value={selectedAppearance.caption_scale}
                        onChange={value => editAppearance({ caption_scale: value })} />
                      <AppearanceColor label="Cor principal das legendas"
                        value={selectedAppearance.caption_color} fallback={activeStyle?.preview.primary ?? '#ffffff'}
                        onChange={value => editAppearance({ caption_color: value })} />
                      {selectedAppearance.captions_enabled && words.length > 0 && (
                        <p className="text-xs text-ink-400">Arraste as legendas na prévia para posicionar.</p>
                      )}
                      {selectedAppearance.caption_xy && (
                        <button className="btn" type="button" onClick={() => editAppearance({ caption_xy: null })}>
                          Restaurar posição das legendas
                        </button>
                      )}
                      <div className="space-y-1">
                        {styles.map(style => (
                          <button key={style.key} type="button" aria-pressed={style.key === selected.caption_style}
                            onClick={() => setStyle(selected, style.key)}
                            className={`block w-full border-l-2 py-2 pl-3 text-left transition-colors ${style.key === selected.caption_style
                              ? 'border-sodium-500 bg-ink-850/60'
                              : 'border-transparent hover:border-ink-700 hover:bg-ink-850/30'}`}>
                            <span className="text-sm text-ink-100">{style.label}</span>
                            <span className="mt-0.5 block text-xs leading-snug text-ink-500">{style.description}</span>
                          </button>
                        ))}
                      </div>
                    </fieldset>
                    <fieldset className="min-w-0 space-y-3 border-t border-ink-700 pt-3">
                      <legend className="eyebrow pr-3">Texto sobreposto</legend>
                      <label className="block text-sm">
                        Texto
                        <input className="mt-2 w-full border border-ink-700 bg-transparent p-2" type="text"
                          maxLength={120} value={selectedAppearance.overlay_text}
                          onChange={event => editAppearance({ overlay_text: event.target.value })} />
                      </label>
                      <label className="block text-sm">
                        Posição do texto
                        <select className="mt-2 w-full border border-ink-700 bg-ink-850 p-2"
                          value={selectedAppearance.overlay_position}
                          onChange={event => editAppearance({ overlay_position: event.target.value as AppearanceSettings['overlay_position'] })}>
                          <option value="default">Padrão</option>
                          {POSITIONS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                          <option value="custom" disabled={!selectedAppearance.overlay_xy}>Personalizada</option>
                        </select>
                      </label>
                      {!!selectedAppearance.overlay_text.trim() && (
                        <p className="text-xs text-ink-400">Arraste o texto na prévia para posicionar.</p>
                      )}
                      <label className="block text-sm">
                        Estilo do texto sobreposto
                        <select className="mt-2 w-full border border-ink-700 bg-ink-850 p-2"
                          value={selectedAppearance.overlay_style}
                          onChange={event => editAppearance({ overlay_style: event.target.value })}>
                          <option value="default">Padrão</option>
                          {styles.map(style => <option key={style.key} value={style.key}>{style.label}</option>)}
                        </select>
                      </label>
                      <AppearanceSlider label="Tamanho do texto sobreposto" min={10} max={200}
                        value={selectedAppearance.overlay_scale}
                        onChange={value => editAppearance({ overlay_scale: value })} />
                      <AppearanceSlider label="Opacidade do texto" value={selectedAppearance.overlay_opacity}
                        onChange={value => editAppearance({ overlay_opacity: value })} />
                      <AppearanceColor label="Cor do texto sobreposto" value={selectedAppearance.overlay_color}
                        fallback={overlayDefaultColor(styles.find(style => style.key === selectedAppearance.overlay_style))}
                        onChange={value => editAppearance({ overlay_color: value })} />
                    </fieldset>
                    <fieldset className="min-w-0 space-y-3 border-t border-ink-700 pt-3">
                      <legend className="eyebrow pr-3">Marca d’água</legend>
                      <label className="block text-sm">
                        Imagem (PNG, JPEG ou WebP)
                        <input className="mt-2 block w-full text-xs" type="file" accept="image/png,image/jpeg,image/webp"
                          onChange={event => {
                            const file = event.currentTarget.files?.[0]
                            if (file) void changeWatermark(selected.id, file)
                            event.currentTarget.value = ''
                          }} />
                      </label>
                      {selectedAppearance.has_watermark && (
                        <>
                          <label className="block text-sm">
                            Posição da marca d’água
                            <select className="mt-2 w-full border border-ink-700 bg-ink-850 p-2"
                              value={selectedAppearance.watermark_position}
                              onChange={event => editAppearance({ watermark_position: event.target.value as AppearancePosition })}>
                              {POSITIONS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                              <option value="custom" disabled={!selectedAppearance.watermark_xy}>Personalizada</option>
                            </select>
                          </label>
                          <p className="text-xs text-ink-400">Arraste a marca d’água na prévia para posicionar.</p>
                          <AppearanceSlider label="Tamanho da marca d’água" min={10} max={200}
                            value={selectedAppearance.watermark_scale}
                            onChange={value => editAppearance({ watermark_scale: value })} />
                          <AppearanceSlider label="Opacidade da marca d’água" value={selectedAppearance.watermark_opacity}
                            onChange={value => editAppearance({ watermark_opacity: value })} />
                          <button className="btn" type="button" onClick={() => void changeWatermark(selected.id)}>
                            Remover marca d’água
                          </button>
                        </>
                      )}
                    </fieldset>
                    <div className="flex flex-wrap gap-2">
                      <button className="btn" type="button" disabled={!selectedAppearance.dirty}
                        onClick={async () => {
                          setSavingAppearance(true)
                          try { await saveAppearance(selectedAppearance) }
                          catch (err) { setError(err as Error) }
                          finally { setSavingAppearance(false) }
                        }}>
                        Salvar aparência
                      </button>
                    </div>
                  </fieldset>
                )}

                <div>
                  <p className="eyebrow border-b border-ink-800 pb-2">Aspect ratio</p>
                  <div className="mt-3 flex gap-2">
                    {RATIOS.map((ratio) => (
                      <button
                        key={ratio}
                        onClick={() => setRatio(selected, ratio)}
                        className={[
                          'numeric btn',
                          ratio === selected.ratio ? 'btn-primary' : 'btn-ghost',
                        ].join(' ')}
                      >
                        {ratio}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="border-t border-ink-800 pt-6">
                  <button
                    onClick={() => exportClip(selected)}
                    disabled={savingAppearance || exporting.has(selected.id) || (selected.editorial_state !== 'legacy'
                      && selected.status !== 'kept' && selected.status !== 'exported')}
                    className="btn btn-primary w-full"
                  >
                    {exporting.has(selected.id) ? 'Rendering…' : 'Export this clip'}
                  </button>

                  {selected.exports.length > 0 && (
                    <ul className="mt-4 space-y-2">
                      {selected.exports.map((record) => (
                        <li
                          key={record.id}
                          className="flex items-baseline justify-between gap-3 text-xs"
                        >
                          <a
                            href={record.download_url}
                            download
                            className="truncate text-sodium-500 underline underline-offset-4"
                          >
                            {record.ratio} · {record.style}
                          </a>
                          <span className="numeric shrink-0 text-ink-600">
                            {formatBytes(record.size_bytes)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </div>
  )
}

function overlayDefaultColor(style?: CaptionStyle) {
  const preview = style?.preview
  if (!preview) return '#ffffff'
  return preview.animation === 'karaoke' ? preview.accent ?? preview.primary : preview.primary
}

function AppearanceColor({ label, value, fallback, onChange }: {
  label: string; value: string | null; fallback: string; onChange: (value: string | null) => void
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <label className="flex items-center gap-2 text-sm">
        <input type="color" className="h-8 w-12 cursor-pointer rounded border border-ink-700 bg-ink-850"
          value={value ?? fallback} onInput={event => onChange(event.currentTarget.value)} />
        {label}
      </label>
      {value && (
        <button className="btn btn-quiet" type="button" onClick={() => onChange(null)} aria-label={`Restaurar ${label.toLowerCase()}`}>
          Cor do estilo
        </button>
      )}
    </div>
  )
}

function AppearanceSlider({ label, value, onChange, min = 0, max = 100, step = 1 }: {
  label: string; value: number; onChange: (value: number) => void; min?: number; max?: number; step?: number
}) {
  return (
    <label className="block text-sm">
      <span className="flex justify-between">
        <span>{label}</span>
        <span className="numeric">{value}%</span>
      </span>
      <input className="mt-2 w-full" aria-label={label} type="range" min={min} max={max} step={step}
        value={value} onChange={event => onChange(Number(event.target.value))} />
    </label>
  )
}

function ClipTitleEditor({ clip, onSaved }: { clip: Clip; onSaved: (clip: Clip) => void }) {
  const [title, setTitle] = useState(clip.title)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [context, setContext] = useState('')
  const [generating, setGenerating] = useState(false)

  useEffect(() => {
    if (clip.status === 'discarded' || (clip.title_suggestions?.length ?? 0) >= 3) return
    let active = true
    const timer = window.setTimeout(() => {
      setGenerating(true)
      void api.fillTitleSuggestions(clip.id, '', false)
        .then(updated => { if (active) onSaved(updated) })
        .catch((failure: Error) => { if (active) setError(failure.message) })
        .finally(() => { if (active) setGenerating(false) })
    }, 400)
    return () => { active = false; window.clearTimeout(timer) }
  }, [clip.id])

  const save = async (value: string) => {
    const clean = value.trim()
    if (!clean || saving) return
    setSaving(true)
    setError('')
    try {
      const updated = await api.patchClip(clip.id, { title: clean })
      onSaved(updated)
      setTitle(updated.title)
    } catch {
      setError('Falha ao salvar o título. Tente novamente.')
    } finally {
      setSaving(false)
    }
  }

  const generate = async () => {
    setGenerating(true)
    setError('')
    try {
      onSaved(await api.fillTitleSuggestions(clip.id, context))
    } catch (failure) {
      setError((failure as Error).message)
    } finally {
      setGenerating(false)
    }
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-3">
        <p className="eyebrow">Título do corte</p>
        <span className="numeric text-xs text-ink-400">{formatDuration(clip.duration_s)} · {
          clip.editorial_state === 'pending' && !clip.editorial_assessed ? 'Não avaliado' : `Score ${clip.score}`
        }</span>
      </div>
      <form className="flex gap-2" onSubmit={(event) => {
        event.preventDefault()
        void save(title)
      }}>
        <input aria-label="Título do corte" className="input min-w-0 flex-1" value={title}
          maxLength={160} onChange={(event) => setTitle(event.target.value)} disabled={saving} />
        <button className="btn btn-primary" disabled={saving || !title.trim() || title.trim() === clip.title}>
          Salvar
        </button>
      </form>
      {(clip.title_suggestions ?? []).map((suggestion) => (
        <button key={suggestion} type="button" aria-pressed={suggestion === clip.title}
          className="btn w-full justify-start text-left" disabled={saving}
          onClick={() => void save(suggestion)}>
          {suggestion}
        </button>
      ))}
      <input aria-label="Contexto visual observado" placeholder="Contexto visual observado (opcional)"
        value={context} onChange={e => setContext(e.target.value)} maxLength={500}
        className="input w-full" disabled={saving} />
      {(
        <button type="button" className="btn" disabled={saving || generating} onClick={() => void generate()}>
          {generating ? 'Gerando sugestões…' : clip.title_suggestions?.length ? 'Regenerar sugestões' : 'Gerar sugestões'}
        </button>
      )}
      {clip.descriptive_title && clip.descriptive_title !== clip.title && (
        <button type="button" className="btn w-full justify-start text-left" disabled={saving}
          onClick={() => void save(clip.descriptive_title ?? '')}>
          Restaurar título descritivo · {clip.descriptive_title}
        </button>
      )}
      {error && <p role="alert" className="text-sm text-signal-bad">{error}</p>}
    </div>
  )
}

function ClipRow({
  clip,
  index,
  selected,
  showThumbnail,
  onSelect,
  onKeep,
  onDiscard,
}: {
  clip: Clip
  index: number
  selected: boolean
  showThumbnail: boolean
  onSelect: () => void
  onKeep: () => void
  onDiscard: () => void
}) {
  return (
    <div
      className={[
        'rise group grid cursor-pointer grid-cols-[2.25rem_1fr] gap-x-3 border-b border-ink-850 py-3 pl-2 transition-colors duration-200',
        selected ? 'bg-ink-850/70' : 'hover:bg-ink-850/35',
        clip.status === 'discarded' ? 'opacity-40' : '',
      ].join(' ')}
      style={{ animationDelay: `${Math.min(index, 10) * 35}ms` }}
      onClick={onSelect}
      role="button"
      aria-pressed={selected}
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter') onSelect()
      }}
    >
      {/* The score is the thing you scan by, so it gets the display face. */}
      <span
        className={[
          'numeric self-start font-display text-2xl leading-none',
          clip.score >= 85 ? 'text-sodium-500' : selected ? 'text-ink-200' : 'text-ink-500',
        ].join(' ')}
      >
        {clip.editorial_state === 'pending' && !clip.editorial_assessed ? '—' : clip.score}
      </span>

      <div className="min-w-0">
        {showThumbnail && (
          <img alt="" loading="lazy" decoding="async"
            width={80} height={45}
            className="float-left me-2 aspect-video w-20 rounded object-cover"
            src={`/api/clips/${clip.id}/thumbnail?v=${clip.start_s}-${clip.end_s}`}
            onError={event => { event.currentTarget.style.display = 'none' }} />
        )}
        <p className="truncate text-[0.9375rem] leading-snug text-ink-100">
          {clip.title || 'Untitled clip'}
        </p>
        <div className="mt-1 flex items-baseline gap-3">
          <span className="numeric text-xs text-ink-500">{formatDuration(clip.duration_s)}</span>
          {clip.editorial_state === 'pending' && <span className="text-xs text-ink-300">
            {clip.editorial_assessed ? 'Revisar' : 'Não avaliado'}
          </span>}
          {clip.editorial_state === 'approved' && <span className="text-xs text-ink-300">Recomendado</span>}
          {clip.user_trimmed && <span className="text-xs text-ink-600">trimmed</span>}
          {clip.exports.length > 0 && (
            <span className="text-xs text-signal-good">exported</span>
          )}

          {/* Secondary actions appear on hover or when the row is current —
              progressive disclosure keeps the scan column clean. */}
          <span
            className={[
              'ml-auto flex gap-3 pr-2 transition-opacity duration-200',
              selected ? 'opacity-100' : 'opacity-0 group-hover:opacity-100',
            ].join(' ')}
          >
            <button
              onClick={(e) => {
                e.stopPropagation()
                onKeep()
              }}
              className={`text-xs ${clip.status === 'kept' ? 'text-signal-good' : 'text-ink-400 hover:text-ink-100'}`}
            >
              {clip.status === 'kept' ? 'kept' : 'keep'}
            </button>
            <button
              onClick={(e) => {
                e.stopPropagation()
                onDiscard()
              }}
              className="text-xs text-ink-400 hover:text-signal-bad"
            >
              {clip.status === 'discarded' ? 'undo' : 'drop'}
            </button>
          </span>
        </div>
      </div>
    </div>
  )
}

function EmptyState({ message }: { message: string | null }) {
  if (message) {
    return (
      <div className="max-w-xl pt-20" role="status">
        <h2 className="font-display text-3xl text-ink-200">Vídeo analisado, sem cortes aprovados</h2>
        <p className="mt-4 text-sm leading-relaxed text-ink-400">{message}</p>
      </div>
    )
  }
  return (
    <div className="max-w-xl pt-20">
      <h2 className="font-display text-3xl text-ink-200">No clips came back.</h2>
      <p className="mt-4 text-sm leading-relaxed text-ink-400">
        The model found nothing self-contained enough to stand alone — which is a real
        answer for some source material, not necessarily a failure.
      </p>
      <p className="mt-3 text-sm leading-relaxed text-ink-400">
        If you expected clips, try a larger provider model, or widen the length range so
        shorter moments qualify.
      </p>
    </div>
  )
}
