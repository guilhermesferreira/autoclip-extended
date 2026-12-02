import { useCallback, useEffect, useRef, useState, type CSSProperties, type HTMLAttributes } from 'react'

import { formatTimecode, type AppearancePosition, type CaptionStyle, type CropPath, type LayerPoint, type Word } from '../api'

const VOLUME_KEY = 'autoclip.volume'

/** Output shapes, matching autoclip.pipeline.export.RATIOS. */
const ASPECTS: Record<string, [number, number]> = {
  '9:16': [9, 16],
  '1:1': [1, 1],
  '16:9': [16, 9],
}

/** Tallest the preview may be, so the transport row stays on screen. */
const MAX_HEIGHT_VH = 62

function readStoredVolume(): number {
  const stored = Number(window.localStorage.getItem(VOLUME_KEY))
  return Number.isFinite(stored) && stored > 0 && stored <= 1 ? stored : 1
}

function layerPosition(position: AppearancePosition, margin: string, point?: LayerPoint | null): CSSProperties {
  if (position === 'custom') {
    // Match the renderer: 100% aligns the far edge of the layer with the frame.
    const [x, y] = (point ?? [5000, 5000]).map(axis => axis / 100)
    return { left: `${x}%`, top: `${y}%`, transform: `translate(${-x}%, ${-y}%)` }
  }
  const [vertical, horizontal] = position.split('-')
  const x = horizontal === 'center'
  const y = vertical === 'middle'
  return {
    left: x ? '50%' : horizontal === 'left' ? margin : undefined,
    right: horizontal === 'right' ? margin : undefined,
    top: y ? '50%' : vertical === 'top' ? margin : undefined,
    bottom: vertical === 'bottom' ? margin : undefined,
    transform: x || y ? `translate(${x ? '-50%' : '0'}, ${y ? '-50%' : '0'})` : undefined,
  }
}

function layerCoordinate(offset: number, available: number) {
  return Math.min(10000, Math.max(0, Math.round(10000 * offset / Math.max(1, available))))
}

function movedLayer(left: number, top: number, width: number, height: number, stage: DOMRect,
                    caption: boolean): LayerPoint {
  if (caption) {
    // ASS anchors captions at the bottom center, regardless of the phrase length.
    const x = Math.max(0, Math.min(left, stage.width - width)) + width / 2
    const y = Math.max(0, Math.min(top, stage.height - height)) + height
    return [layerCoordinate(x, stage.width), layerCoordinate(y, stage.height)]
  }
  return [layerCoordinate(left, stage.width - width), layerCoordinate(top, stage.height - height)]
}

const DRAGGABLE_LAYER = 'cursor-move touch-none select-none focus-visible:outline focus-visible:outline-sodium-500'

const ARROW_MOVES: Partial<Record<string, LayerPoint>> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
}

/**
 * 9:16 preview of one clip, with a CSS approximation of the burned captions.
 *
 * The approximation is deliberate: rendering the real ASS would mean shipping a
 * subtitle engine to the browser. What matters at review time is timing, word
 * grouping, and whether the style reads at all — the final look comes from
 * libass at export.
 */
export function ClipPlayer({
  src,
  compatibleSrc,
  selectionKey,
  startS,
  endS,
  words,
  style,
  ratio,
  cropPath,
  fullFrame = false,
  mediaOffset = 0,
  captionScale = 100,
  captionsEnabled = true,
  captionPoint,
  captionColor,
  onMoveCaptions,
  overlayText = '',
  overlayPosition = 'default',
  overlayPoint,
  onMoveOverlay,
  overlayStyle,
  overlayColor,
  overlayOpacity = 100,
  overlayScale = 100,
  watermarkUrl,
  watermarkPosition = 'bottom-right',
  watermarkPoint,
  onMoveWatermark,
  watermarkOpacity = 100,
  watermarkScale = 100,
}: {
  src: string
  compatibleSrc?: string
  selectionKey?: string
  startS: number
  endS: number
  words: Word[]
  style: CaptionStyle | undefined
  ratio: string
  cropPath?: CropPath | null
  fullFrame?: boolean
  mediaOffset?: number
  captionScale?: number
  captionsEnabled?: boolean
  captionPoint?: LayerPoint | null
  captionColor?: string | null
  onMoveCaptions?: (point: LayerPoint) => void
  overlayText?: string
  overlayPosition?: AppearancePosition | 'default'
  overlayPoint?: LayerPoint | null
  onMoveOverlay?: (point: LayerPoint) => void
  overlayStyle?: CaptionStyle
  overlayColor?: string | null
  overlayOpacity?: number
  overlayScale?: number
  watermarkUrl?: string
  watermarkPosition?: AppearancePosition
  watermarkPoint?: LayerPoint | null
  onMoveWatermark?: (point: LayerPoint) => void
  watermarkOpacity?: number
  watermarkScale?: number
}) {
  const video = useRef<HTMLVideoElement>(null)
  const inset = useRef<HTMLCanvasElement>(null)
  const frame = useRef<HTMLDivElement>(null)
  const drag = useRef<{ pointer: number; offsetX: number; offsetY: number; width: number; height: number } | null>(null)
  const [playing, setPlaying] = useState(false)
  const [mediaState, setMediaState] = useState<'loading' | 'ready' | 'error'>('loading')
  const [failedSource, setFailedSource] = useState<string>()
  const useCompatible = failedSource === src && !!compatibleSrc
  const videoSrc = useCompatible ? compatibleSrc : src
  const offset = useCompatible || !compatibleSrc ? mediaOffset : 0
  const [time, setTime] = useState(startS)
  const [volume, setVolume] = useState(readStoredVolume)
  const [muted, setMuted] = useState(false)
  const [nativeControls, setNativeControls] = useState(false)
  const [audioCheck, setAudioCheck] = useState<AudioCheck | null>(null)
  const [checking, setChecking] = useState(false)
  const [watermarkImage, setWatermarkImage] = useState<{ url: string; aspect: number } | null>(null)

  const layerControls = (label: string, move?: (point: LayerPoint) => void, caption = false): HTMLAttributes<HTMLElement> => {
    if (!move) return {}
    return {
      role: 'group',
      'aria-label': label,
      tabIndex: 0,
      onPointerDown: event => {
        if (event.button !== 0 || drag.current) return
        const box = event.currentTarget.getBoundingClientRect()
        drag.current = {
          pointer: event.pointerId, offsetX: event.clientX - box.left, offsetY: event.clientY - box.top,
          width: box.width, height: box.height,
        }
        if (caption) video.current?.pause()
        event.currentTarget.focus({ preventScroll: true })
        event.currentTarget.setPointerCapture(event.pointerId)
        event.preventDefault()
      },
      onPointerMove: event => {
        const active = drag.current
        if (active?.pointer !== event.pointerId || !frame.current) return
        const stage = frame.current.getBoundingClientRect()
        move(movedLayer(event.clientX - stage.left - active.offsetX, event.clientY - stage.top - active.offsetY,
                       active.width, active.height, stage, caption))
      },
      onLostPointerCapture: event => {
        if (drag.current?.pointer === event.pointerId) drag.current = null
      },
      onClick: event => event.stopPropagation(),
      onKeyDown: event => {
        event.stopPropagation()
        const direction = ARROW_MOVES[event.key]
        if (!direction || !frame.current) return
        event.preventDefault()
        const stage = frame.current.getBoundingClientRect()
        const box = event.currentTarget.getBoundingClientRect()
        const step = event.shiftKey ? .05 : .01
        const roomX = stage.width - box.width
        const roomY = stage.height - box.height
        move(movedLayer(box.left - stage.left + direction[0] * step * roomX,
                       box.top - stage.top + direction[1] * step * roomY, box.width, box.height, stage, caption))
      },
    }
  }

  const runAudioCheck = async () => {
    const element = video.current
    if (!element) return
    setChecking(true)
    setAudioCheck(null)
    try {
      setAudioCheck(await measureOutputLevel(element))
    } catch (error) {
      setAudioCheck({ ok: false, peakDb: null, detail: String(error) })
    } finally {
      setChecking(false)
      setPlaying(!element.paused)
    }
  }

  // Kept in sync imperatively: volume and muted are element properties, not
  // attributes, so React won't apply them from JSX on later renders.
  useEffect(() => {
    const element = video.current
    if (!element) return
    element.volume = volume
    element.muted = muted
    window.localStorage.setItem(VOLUME_KEY, String(volume))
  }, [volume, muted])

  // Re-seek whenever the clip or its trim changes, so the preview always starts
  // where the export will.
  useEffect(() => {
    const element = video.current
    if (!element) return
    element.currentTime = Math.max(0, startS - offset)
    drag.current = null
    setAudioCheck(null)
    setTime(startS)
    setPlaying(false)
    element.pause()
  }, [videoSrc, startS, offset, selectionKey])

  useEffect(() => {
    const element = video.current
    setMediaState(element && element.readyState >= 2 ? 'ready' : 'loading')
  }, [videoSrc])

  const onTimeUpdate = useCallback(() => {
    const element = video.current
    if (!element) return
    const sourceTime = element.currentTime + offset
    if (sourceTime >= endS) {
      element.pause()
      element.currentTime = startS - offset
      setPlaying(false)
      setTime(startS)
      return
    }
    setTime(sourceTime)
  }, [endS, startS, offset])

  const toggle = () => {
    const element = video.current
    if (!element) return
    if (element.paused) {
      const sourceTime = element.currentTime + offset
      if (sourceTime < startS || sourceTime >= endS) {
        element.currentTime = startS - offset
      }
      void element.play().catch((error: unknown) => {
        if (error instanceof DOMException && error.name === 'NotSupportedError') handleMediaError()
      })
    } else {
      element.pause()
      setPlaying(false)
    }
  }

  const handleMediaError = () => {
    if (compatibleSrc && !useCompatible) {
      setFailedSource(src)
      setMediaState('loading')
    } else {
      setMediaState('error')
    }
    setPlaying(false)
  }

  const elapsed = Math.max(0, time - startS)
  const duration = Math.max(0.01, endS - startS)

  const cropStyle = fullFrame ? null : cropWindowStyle(cropPath, elapsed)
  const currentSegment = cropPath?.segments.find(segment => elapsed >= segment.start_s && elapsed < segment.end_s)
  const camera = fullFrame ? null : currentSegment?.facecam
  useEffect(() => {
    const media = video.current
    const canvas = inset.current
    if (!media || !canvas || !camera || !cropPath) return
    const context = canvas.getContext('2d')
    if (!context) return
    let animation: number
    const paint = () => {
      if (media.readyState >= 2) {
        const sx = media.videoWidth / cropPath.source_width
        const sy = media.videoHeight / cropPath.source_height
        context.drawImage(media, camera.x * sx, camera.y * sy, camera.width * sx, camera.height * sy,
                          0, 0, canvas.width, canvas.height)
      }
      if (!media.paused) animation = requestAnimationFrame(paint)
    }
    const update = () => {
      cancelAnimationFrame(animation)
      paint()
    }
    media.addEventListener('play', update)
    media.addEventListener('seeked', update)
    media.addEventListener('loadeddata', update)
    paint()
    return () => {
      cancelAnimationFrame(animation)
      media.removeEventListener('play', update)
      media.removeEventListener('seeked', update)
      media.removeEventListener('loadeddata', update)
    }
  }, [camera, cropPath, videoSrc])
  const [aspectW, aspectH] = ASPECTS[ratio] ?? ASPECTS['9:16']
  const logoAspect = watermarkImage?.url === watermarkUrl ? watermarkImage?.aspect : undefined
  const predictedLogoWidth = logoAspect ? Math.min(18, 12 * logoAspect * aspectH / aspectW) : 18
  const maxLogoHeight = 12 * watermarkScale / 100
  // Height alone can't bound the box: with width:100% and an aspect-ratio, a
  // max-height clamp shortens the element without narrowing it, so the rendered
  // shape stops matching the ratio — a 9:16 preview ends up looking square.
  // Deriving a matching max-width makes the box shrink along both axes instead.
  const maxWidth = `${((MAX_HEIGHT_VH * aspectW) / aspectH).toFixed(3)}vh`

  return (
    <div className="mx-auto flex w-full flex-col items-stretch" style={{ maxWidth }}>
      <div
        ref={frame}
        className="relative w-full overflow-hidden bg-ink-850"
        style={{ aspectRatio: `${aspectW} / ${aspectH}`, containerType: 'size' }}
        onClick={event => {
          if (!nativeControls || event.target !== video.current) toggle()
        }}
      >
        <video
          ref={video}
          src={videoSrc}
          className={cropStyle ? 'absolute max-w-none' : fullFrame ? 'size-full object-contain' : 'size-full object-cover'}
          style={cropStyle ?? undefined}
          onTimeUpdate={onTimeUpdate}
          onLoadedData={() => setMediaState('ready')}
          onError={handleMediaError}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          preload="auto"
          playsInline
          controls={nativeControls}
        />
        {camera && (
          <canvas ref={inset} width={320} height={240} aria-label="Facecam detectada"
            className="pointer-events-none absolute right-[4%] top-[4%] w-[36%]" />
        )}

        {captionsEnabled && time >= startS && time < endS && (
          <CaptionOverlay words={words} time={time} style={style} scale={captionScale}
            point={captionPoint} color={captionColor} showSample={!playing && !!onMoveCaptions}
            controls={layerControls('Posicionar legendas', onMoveCaptions, true)} />
        )}
        {overlayText.trim() && overlayOpacity > 0 && (
          <div {...layerControls('Posicionar texto sobreposto', onMoveOverlay)}
            className={`absolute w-max max-w-[90%] break-words text-center leading-[1.15] ${onMoveOverlay
              ? DRAGGABLE_LAYER
              : 'pointer-events-none'}`}
            style={{ ...(overlayPosition === 'default'
              ? { left: '50%', top: ratio === '16:9' ? '46%' : '38%', transform: 'translateX(-50%)' }
              : layerPosition(overlayPosition, '5%', overlayPoint)), ...overlayTextStyle(overlayScale, overlayStyle, overlayColor),
              opacity: overlayOpacity / 100 }}>
            {overlayText}
          </div>
        )}
        {watermarkUrl && watermarkOpacity > 0 && (
          <img alt="" src={watermarkUrl} draggable={false}
            {...layerControls('Posicionar marca d’água', onMoveWatermark)}
            className={`absolute object-contain ${onMoveWatermark
              ? DRAGGABLE_LAYER
              : 'pointer-events-none'}`}
            onLoad={event => {
              const { naturalWidth, naturalHeight } = event.currentTarget
              if (naturalHeight) setWatermarkImage({ url: watermarkUrl, aspect: naturalWidth / naturalHeight })
            }}
            style={{
              ...layerPosition(watermarkPosition, '4%', watermarkPoint), opacity: watermarkOpacity / 100,
              width: `${predictedLogoWidth * watermarkScale / 100}%`, maxHeight: `${maxLogoHeight}%`,
            }} />
        )}

        {mediaState !== 'ready' ? (
          <div className="pointer-events-none absolute inset-0 grid place-items-center p-4 text-center text-sm text-ink-300" role="status">
            {mediaState === 'loading' ? 'Preparando a prévia do vídeo…' : 'Não foi possível reproduzir a prévia.'}
          </div>
        ) : !playing && (
          <div className="pointer-events-none absolute inset-0 grid place-items-center">
            <span className="grid size-16 place-items-center rounded-full bg-ink-900/70 pl-1 text-2xl text-ink-100 backdrop-blur-[2px]">
              ▶
            </span>
          </div>
        )}
      </div>

      <div className="mt-3 flex w-full items-center gap-4">
        <button onClick={toggle} className="btn btn-quiet -ml-1 w-14 justify-start">
          {playing ? 'Pause' : 'Play'}
        </button>

        <VolumeControl
          volume={volume}
          muted={muted}
          onVolume={(next) => {
            setVolume(next)
            // Dragging the slider up is an unambiguous "I want to hear this".
            if (next > 0) setMuted(false)
          }}
          onToggleMute={() => setMuted((current) => !current)}
        />

        <div className="h-px flex-1 bg-ink-800">
          <div
            className="h-px origin-left bg-sodium-500"
            style={{ transform: `scaleX(${elapsed / duration})` }}
          />
        </div>
        <span className="numeric text-xs text-ink-500">
          {formatTimecode(elapsed)} / {formatTimecode(duration)}
        </span>
      </div>

      {(muted || volume === 0) && (
        <p className="mt-2 text-xs text-sodium-500">
          Audio is muted — click the speaker to unmute.
        </p>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1">
        <button onClick={runAudioCheck} disabled={checking} className="btn btn-quiet -ml-1">
          {checking ? 'Listening…' : 'Test audio'}
        </button>
        <button
          onClick={() => setNativeControls((current) => !current)}
          className="btn btn-quiet"
        >
          {nativeControls ? 'Hide browser controls' : 'Browser controls'}
        </button>
      </div>

      {audioCheck && (
        <p
          className={`mt-1 max-w-prose text-xs leading-relaxed ${
            audioCheck.ok ? 'text-ink-400' : 'text-sodium-500'
          }`}
        >
          {audioCheck.detail}
        </p>
      )}
    </div>
  )
}

interface AudioCheck {
  ok: boolean
  peakDb: number | null
  detail: string
}

/**
 * Measure the real signal level leaving the video element.
 *
 * "Is it muted?" is otherwise unanswerable from inside the page: a muted tab, a
 * silenced app in the OS mixer, and audio routed to a disconnected output all
 * look identical, and none of them are distinguishable from a bug in here.
 *
 * ``captureStream`` taps the element's output rather than rerouting it, so
 * measuring cannot itself cause the silence being investigated. The analyser is
 * deliberately never connected to the context destination — doing so would play
 * the audio a second time.
 */
async function measureOutputLevel(element: HTMLVideoElement): Promise<AudioCheck> {
  const capture =
    (element as HTMLVideoElement & { captureStream?: () => MediaStream }).captureStream ??
    (element as HTMLVideoElement & { mozCaptureStream?: () => MediaStream }).mozCaptureStream

  if (!capture) {
    return {
      ok: false,
      peakDb: null,
      detail: "This browser can't measure audio output. Try the browser controls instead.",
    }
  }

  const wasPaused = element.paused
  if (wasPaused) await element.play()

  const stream = capture.call(element)
  const tracks = stream.getAudioTracks()
  if (tracks.length === 0) {
    if (wasPaused) element.pause()
    return {
      ok: false,
      peakDb: null,
      detail: 'This video exposes no audio track at all — that is a problem in AutoClip.',
    }
  }

  const context = new AudioContext()
  const analyser = context.createAnalyser()
  analyser.fftSize = 2048
  context.createMediaStreamSource(stream).connect(analyser)

  const samples = new Float32Array(analyser.fftSize)
  let peak = 0
  for (let i = 0; i < 24; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 50))
    analyser.getFloatTimeDomainData(samples)
    for (const sample of samples) peak = Math.max(peak, Math.abs(sample))
  }

  await context.close()
  if (wasPaused) element.pause()

  if (peak <= 0.005) {
    return {
      ok: false,
      peakDb: null,
      detail:
        'No signal is leaving the player. Either the clip really is silent, or the ' +
        'player is muted — check the speaker icon above.',
    }
  }

  const peakDb = 20 * Math.log10(peak)
  return {
    ok: true,
    peakDb,
    detail:
      `Audio is leaving the player at ${peakDb.toFixed(1)} dBFS — the app is producing sound. ` +
      'If you still hear nothing, it is between the browser and your speakers: right-click ' +
      'this tab and check for "Unmute site", then check Windows Volume Mixer and your ' +
      'output device.',
  }
}

/**
 * Position the source video so the preview box shows the crop the renderer will.
 *
 * Everything is expressed as a percentage of the crop window, which makes it
 * independent of how large the preview happens to be drawn. Returns null when
 * there is no crop path — the caller then falls back to a centre crop, which is
 * what the renderer does in that case too.
 */
function cropWindowStyle(
  cropPath: CropPath | null | undefined,
  elapsed: number,
): React.CSSProperties | null {
  if (!cropPath || cropPath.segments.length === 0) return null

  const segment =
    cropPath.segments.find((s) => elapsed >= s.start_s && elapsed < s.end_s) ??
    cropPath.segments[cropPath.segments.length - 1]

  // A fitted segment shows the whole frame over a blur rather than cropping.
  // Letting it fall through to object-contain is closer than any crop would be.
  if (segment.fit) return null

  const { x, y } = interpolate(segment.keyframes, elapsed)
  const { source_width: sourceW, source_height: sourceH } = cropPath

  return {
    width: `${(sourceW / segment.width) * 100}%`,
    height: `${(sourceH / segment.height) * 100}%`,
    left: `${(-x / segment.width) * 100}%`,
    top: `${(-y / segment.height) * 100}%`,
  }
}

/** Piecewise-linear lookup, matching croppath.axis_expression on the server. */
function interpolate(
  keyframes: { t: number; x: number; y: number }[],
  t: number,
): { x: number; y: number } {
  if (keyframes.length === 0) return { x: 0, y: 0 }
  if (keyframes.length === 1) return { x: keyframes[0].x, y: keyframes[0].y }

  if (t <= keyframes[0].t) return { x: keyframes[0].x, y: keyframes[0].y }
  const last = keyframes[keyframes.length - 1]
  if (t >= last.t) return { x: last.x, y: last.y }

  for (let i = 0; i < keyframes.length - 1; i += 1) {
    const a = keyframes[i]
    const b = keyframes[i + 1]
    if (t >= a.t && t <= b.t) {
      const span = b.t - a.t
      const ratio = span > 0 ? (t - a.t) / span : 0
      return { x: a.x + (b.x - a.x) * ratio, y: a.y + (b.y - a.y) * ratio }
    }
  }

  return { x: last.x, y: last.y }
}

/**
 * Mute toggle and volume slider.
 *
 * Not optional chrome: without it there is no way to see whether the preview is
 * silent because it's muted or because something upstream is wrong, and no way
 * to do anything about it. The slider stays visible rather than hiding behind a
 * hover, because "is this thing muted?" is a question you ask at a glance.
 */
function VolumeControl({
  volume,
  muted,
  onVolume,
  onToggleMute,
}: {
  volume: number
  muted: boolean
  onVolume: (value: number) => void
  onToggleMute: () => void
}) {
  const silent = muted || volume === 0

  return (
    <div className="flex items-center gap-2">
      <button
        onClick={onToggleMute}
        className={`btn btn-quiet px-1 ${silent ? 'text-sodium-500' : ''}`}
        aria-label={silent ? 'Unmute' : 'Mute'}
        title={silent ? 'Unmute' : 'Mute'}
      >
        <SpeakerIcon silent={silent} level={volume} />
      </button>
      <input
        type="range"
        min={0}
        max={1}
        step={0.05}
        value={silent ? 0 : volume}
        onChange={(e) => onVolume(Number(e.target.value))}
        aria-label="Volume"
        className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-ink-700 accent-sodium-500"
      />
    </div>
  )
}

function SpeakerIcon({ silent, level }: { silent: boolean; level: number }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden>
      <path
        d="M11 5 6 9H3v6h3l5 4V5Z"
        fill="currentColor"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      {silent ? (
        <path
          d="m16 9 5 6m0-6-5 6"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
      ) : (
        <>
          <path
            d="M15.5 9.5a3.5 3.5 0 0 1 0 5"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
          />
          {level > 0.5 && (
            <path
              d="M18.5 7a7 7 0 0 1 0 10"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
          )}
        </>
      )}
    </svg>
  )
}

function overlayTextStyle(scale: number, style?: CaptionStyle, color?: string | null): CSSProperties {
  const factor = scale / 100
  if (!style) return {
    fontSize: `${2.9 * factor}cqh`, fontWeight: 600, color: color ?? '#fff',
    textShadow: `0 ${factor}px ${3 * factor}px #000, 0 0 ${2 * factor}px #000`,
  }
  const preview = style.preview
  const outlineWidth = preview.outlineWidth * factor
  return {
    fontFamily: preview.font === 'Anton' ? 'Anton, Impact, sans-serif' : 'Inter, sans-serif',
    fontWeight: 400,
    color: color ?? (preview.animation === 'karaoke' ? preview.accent ?? preview.primary : preview.primary),
    fontSize: `min(${preview.sizeRatio * scale}cqh, ${9.5 * factor}cqw)`,
    textTransform: preview.allCaps ? 'uppercase' : 'none',
    textShadow: preview.boxed ? undefined
      : `0 0 ${outlineWidth}px ${preview.outline}, 0 0 ${outlineWidth}px ${preview.outline}`,
    backgroundColor: preview.boxed
      ? `color-mix(in srgb, ${preview.boxColour} ${preview.boxOpacity * 100}%, transparent)` : undefined,
    padding: preview.boxed ? `${6 * factor}px` : undefined,
  }
}

/** Group words the way the ASS generator does, then show the active group. */
function CaptionOverlay({
  words,
  time,
  style,
  scale,
  point,
  color,
  showSample,
  controls,
}: {
  words: Word[]
  time: number
  style: CaptionStyle | undefined
  scale: number
  point?: LayerPoint | null
  color?: string | null
  showSample: boolean
  controls: HTMLAttributes<HTMLElement>
}) {
  if (!style || words.length === 0) return null

  const groups = groupWords(words, style.preview.maxWords)
  const scales = style.preview.animation === 'scale' && Boolean(style.preview.accent)
  const active = groups.find((group) => scales
    ? group.some((word) => time >= word.start && time < word.end)
    : time >= group[0].start && time < group[group.length - 1].end)
    ?? (showSample ? groups.find(group => group[0].start > time) ?? groups.at(-1) : undefined)
  if (!active) return null
  const activeIndex = active.reduce((last, word, index) =>
    time >= word.start && time < word.end ? index : last, -1)

  const { primary, accent, allCaps, outlineWidth, boxed, marginRatio, sizeRatio } = style.preview
  const x = (point?.[0] ?? 5000) / 100

  return (
      <p {...controls}
        className={`absolute w-max text-center leading-[1.15] ${controls.onPointerDown ? DRAGGABLE_LAYER : 'pointer-events-none'}`}
        style={{
          left: `${x}%`,
          ...(point
            ? { top: `${point[1] / 100}%`, transform: 'translate(-50%, -100%)',
                maxWidth: `min(calc(100cqw - 6cqh), ${2 * Math.min(x, 100 - x)}cqw)` }
            : { bottom: `${marginRatio * 100}%`, transform: 'translateX(-50%)', maxWidth: '88%' }),
          fontFamily: style.preview.font === 'Anton' ? 'Anton, Impact, sans-serif' : undefined,
          fontSize: `${sizeRatio * scale}cqh`,
          fontWeight: boxed || style.preview.font === 'Anton' ? 400 : 600,
          textTransform: allCaps ? 'uppercase' : 'none',
          color: color ?? primary,
          textShadow: boxed
            ? undefined
            : `0 0 ${outlineWidth}px #000, 0 0 ${outlineWidth * 2}px #000`,
          background: boxed ? 'rgba(0,0,0,0.78)' : undefined,
          padding: boxed ? '0.15em 0.4em' : undefined,
        }}
      >
        {active.map((word, index) => {
          const isActive = index === activeIndex
          return (
            <span
              key={`${word.start}-${index}`}
              style={{
                color: isActive && accent ? accent : undefined,
                display: 'inline-block',
                transform: isActive && accent ? 'scale(1.08)' : undefined,
                transition: 'transform 120ms cubic-bezier(0.16,1,0.3,1)',
                marginInline: '0.14em',
              }}
            >
              {allCaps ? word.text.toUpperCase() : word.text}
            </span>
          )
        })}
      </p>
  )
}

function groupWords(words: Word[], maxWords: number): Word[][] {
  const groups: Word[][] = []
  let current: Word[] = []

  for (const [index, word] of words.entries()) {
    if (current.length > 0) {
      const gap = word.start - current[current.length - 1].end
      if (gap > 0.4 || current.length >= maxWords
          || current.map((item) => item.text).join(' ').length + word.text.length + 1 > 34) {
        groups.push(current)
        current = []
      }
    }
    current.push(word)
    if (/[.!?…]$/.test(word.text.trim()) && index !== words.length - 1) {
      groups.push(current)
      current = []
    }
  }
  if (current.length > 0) groups.push(current)
  return groups
}
