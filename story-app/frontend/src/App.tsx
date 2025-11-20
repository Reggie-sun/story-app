import React, { useEffect, useMemo, useState } from 'react'
import Controls from './components/Controls'
import Uploader from './components/Uploader'
import { generateStory, generateImage } from './lib/api'

const DEFAULT_STORY = '亚托克斯在符文大陆乱杀，整个符文之地都在他的暗裔屠刀之下颤抖。'
const DEFAULT_NEGATIVE_PROMPT = 'blurry, low quality, low resolution, pixelated, bad anatomy, deformed, disfigured, extra limbs, missing fingers, ugly, distorted face, wrong proportions, poorly drawn, out of frame, watermark, text, signature, logo, cropped, artifacts, noise, oversaturated, underexposed'

function stripPagePrefix(text: string) {
  return text.replace(/^Page\s*\d+\s*(?:[:：\-–—\.]*)\s*/i, '').trim()
}

function normalizePageText(raw: string, pageNumber: number) {
  const placeholder = `[Page ${pageNumber}] 内容缺失，请重新生成。`
  if (!raw || !raw.trim()) {
    return placeholder
  }
  const lines = raw
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map(line => line.replace(/^\s*#{1,6}\s*/, '').replace(/^\s*[-*+]\s+/, ''))
  const markdownClean = lines
    .join(' ')
    .replace(/[*_`~]/g, '')
    .replace(/\s+/g, ' ')
  const withoutPrefix = stripPagePrefix(markdownClean)
  const finalText = withoutPrefix.trim()
  if (!finalText || /^[-*_#\s]+$/.test(finalText)) {
    return placeholder
  }
  return finalText
}

export default function App() {
  const [inputText, setInputText] = useState(DEFAULT_STORY)
  const [characterProfile, setCharacterProfile] = useState('')
  const [name, setName] = useState('亚托克斯')
  const [numPages, setNumPages] = useState(6)
  const [words, setWords] = useState(120)
  const [seed, setSeed] = useState<number | undefined>(undefined)
  const [steps, setSteps] = useState(36)
  const [scale, setScale] = useState(8)
  const [busy, setBusy] = useState(false)
  const [pages, setPages] = useState<{ page: number; text: string }[]>([])
  const [blueprint, setBlueprint] = useState<string>('')
  const [pageImages, setPageImages] = useState<Record<number, { src: string; caption?: string }>>({})
  const [imageStatus, setImageStatus] = useState<Record<number, 'idle' | 'pending' | 'success' | 'error'>>({})
  const [negativePrompt, setNegativePrompt] = useState(DEFAULT_NEGATIVE_PROMPT)
  const [enableCanon, setEnableCanon] = useState(false)
  const [canonText, setCanonText] = useState('')
  const [canonError, setCanonError] = useState<string | null>(null)
  const [characterCanon, setCharacterCanon] = useState<Record<string, any> | undefined>(undefined)
  const [useControlnet, setUseControlnet] = useState(true)
  const [controlType, setControlType] = useState<'canny' | 'openpose' | 'depth' | 'lineart'>('canny')
  const [controlStrength, setControlStrength] = useState(1)
  const [cannyLow, setCannyLow] = useState(100)
  const [cannyHigh, setCannyHigh] = useState(200)
  const [characterPriority, setCharacterPriority] = useState<'upload' | 'text' | 'balanced'>('balanced')
  const [characterMode, setCharacterMode] = useState<'image' | 'text'>('text')
  const [controlImage, setControlImage] = useState<string | undefined>(undefined)
  const [autoCanonFromUpload, setAutoCanonFromUpload] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const baseStoryReady = useMemo(
    () => inputText.trim().length > 0 && name.trim().length > 0,
    [inputText, name]
  )
  const hasCharacterProfile = characterProfile.trim().length > 0
  const hasReferenceImage = Boolean(controlImage)
  const characterSourceReady = useMemo(() => {
    if (characterMode === 'image') {
      // 图片模式：只要上传了参考图就允许生成故事
      return hasReferenceImage
    }
    return hasCharacterProfile
  }, [characterMode, hasCharacterProfile, hasReferenceImage])
  const canGenerateStory = baseStoryReady && characterSourceReady

  useEffect(() => {
    if (characterMode === 'image') {
      setEnableCanon(false)
      setCharacterCanon(undefined)
      setCanonText('')
    }
  }, [characterMode])

  function parseCanonText(value: string) {
    setCanonText(value)
    if (!value.trim()) {
      setCharacterCanon(undefined)
      setCanonError(null)
      return
    }
    try {
      const parsed = JSON.parse(value)
      setCharacterCanon(parsed)
      setCanonError(null)
    } catch (err) {
      setCanonError(err instanceof Error ? err.message : String(err))
    }
  }

  type StoryResult = { pages: { page: number; text: string }[]; blueprint: string }

  async function onGenerateStory(options: { skipBusy?: boolean } = {}): Promise<StoryResult> {
    if (!canGenerateStory) {
      throw new Error('角色信息未完善，无法生成故事')
    }
    const useBusyFlag = !options.skipBusy
    if (useBusyFlag) {
      setBusy(true)
    }
    setError(null)
    try {
      const prof = characterProfile.trim() || 'Use the character name to infer appearance and keep it consistent.'
      const storyPrompt = `[Character Profile]
${prof}

[Story Setup]
${inputText}`.trim()
      const res = await generateStory({
        character_name: name,
        input_text: storyPrompt,
        num_pages: numPages,
        target_words: words,
        character_image_base64: controlImage ?? null,
        enable_canon_mode: characterMode === 'text' && enableCanon,
        character_canon: characterMode === 'text' && enableCanon ? characterCanon : undefined
      })
      const normalizedPages = res.pages.map(p => ({
        page: p.page,
        text: normalizePageText(p.text, p.page)
      }))
      setPages(normalizedPages)
      const blueprintText = res.image_blueprint ?? ''
      setBlueprint(blueprintText)
      setPageImages({})
      setImageStatus({})
      return { pages: normalizedPages, blueprint: blueprintText }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setError(msg)
      throw err
    } finally {
      if (useBusyFlag) {
        setBusy(false)
      }
    }
  }

  async function onGenerateImages(
    pagesOverride?: { page: number; text: string }[],
    blueprintOverride?: string,
    options: { skipBusy?: boolean } = {}
  ) {
    const workPages = pagesOverride ?? pages
    if (!workPages.length) {
      throw new Error('请先生成故事页内容')
    }
    const workBlueprint = blueprintOverride ?? blueprint
    const useBusyFlag = !options.skipBusy
    if (useBusyFlag) {
      setBusy(true)
    }
    setError(null)
    console.log('Generate Images triggered', { pages: workPages.length, blueprint: workBlueprint })
    const initialStatus = workPages.reduce<Record<number, 'idle' | 'pending' | 'success' | 'error'>>((acc, p) => {
      acc[p.page] = 'pending'
      return acc
    }, {})
    setImageStatus(initialStatus)
    try {
      const priorityForRequest = characterMode === 'image' ? 'upload' : 'text'
      for (const page of workPages) {
        console.log('Requesting image for page', page.page)
        try {
          const resp = await generateImage({
            scene_text: page.text,
            character_blueprint: workBlueprint,
            negative_prompt: negativePrompt,
            seed: seed !== undefined ? seed + page.page : undefined,
            guidance_scale: scale,
            steps,
            enable_canon_mode: characterMode === 'text' && enableCanon,
            character_canon: characterMode === 'text' && enableCanon ? characterCanon : undefined,
            use_controlnet: useControlnet,
            control_type: controlType,
            control_strength: controlStrength,
            canny_low: cannyLow,
            canny_high: cannyHigh,
            character_priority: priorityForRequest,
            // Always pass the uploaded reference when in image mode or when ControlNet is on,
            // so IP-Adapter/ControlNet can keep the character identity consistent.
            control_image_base64: controlImage && (useControlnet || characterMode === 'image') ? controlImage : undefined,
            character_mode: characterMode
          })
          setPageImages(prev => ({
            ...prev,
            [page.page]: { src: resp.image_base64, caption: `Page ${page.page}` }
          }))
          setImageStatus(prev => ({ ...prev, [page.page]: 'success' }))
        } catch (pageErr) {
          console.error('Image generation failed for page', page.page, pageErr)
          setImageStatus(prev => ({ ...prev, [page.page]: 'error' }))
          setError(prevErr => prevErr ?? (pageErr instanceof Error ? pageErr.message : String(pageErr)))
        }
      }
      console.log('Image generation completed')
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setError(msg)
      console.error('Image generation failed', err)
      throw err
    } finally {
      if (useBusyFlag) {
        setBusy(false)
      }
    }
  }

  async function handleFullGeneration() {
    if (!canGenerateStory) {
      setError('请先完善人物设定（文字或上传图片）。')
      return
    }
    try {
      setBusy(true)
      setError(null)
      const storyResult = await onGenerateStory({ skipBusy: true })
      await onGenerateImages(storyResult.pages, storyResult.blueprint, { skipBusy: true })
    } catch (err) {
      // error already captured
    } finally {
      setBusy(false)
    }
  }

  function handleControlImageChange(dataUrl?: string) {
    setControlImage(dataUrl)
    if (dataUrl) {
      if (characterMode === 'image') {
        setUseControlnet(true)
        setCharacterPriority('upload')
        setControlStrength(prev => (prev < 1.2 ? 1.3 : prev))
        setEnableCanon(false)
        setCharacterCanon(undefined)
        setCanonText('')
        setCanonError(null)
        setAutoCanonFromUpload(true)
      } else {
        setAutoCanonFromUpload(false)
      }
    } else if (autoCanonFromUpload) {
      setAutoCanonFromUpload(false)
      setEnableCanon(false)
      setCharacterCanon(undefined)
      setCanonText('')
      setCharacterPriority('balanced')
      setControlStrength(1)
    }
  }

  return (
    <div className="min-h-screen bg-gray-100 p-6">
      <div className="mx-auto grid max-w-6xl gap-6">
        <div className="rounded-2xl bg-white p-6 shadow">
          <h1 className="text-2xl font-semibold mb-4">Step 1 · 角色设定 + 故事素材</h1>
          <div className="space-y-4">
            <label className="block text-sm font-medium">Character name
              <input className="mt-1 w-full rounded-md border px-3 py-2" value={name} onChange={e => setName(e.target.value)} />
            </label>
            <label className="block text-sm font-medium">Story setup
              <textarea className="mt-1 w-full rounded-md border px-3 py-2" rows={6} value={inputText} onChange={e => setInputText(e.target.value)} />
            </label>
            <label className="block text-sm font-medium">角色设定（外貌 + 身份）
              <textarea
                className="mt-1 w-full rounded-md border px-3 py-2"
                rows={3}
                placeholder="例如：身披黑色恶魔铠甲、红色长发、红眼，手持巨剑的暗裔战士，性格冷酷寡言。"
                value={characterProfile}
                onChange={e => setCharacterProfile(e.target.value)}
              />
            </label>
            <Controls
              numPages={numPages}
              setNumPages={setNumPages}
              words={words}
              setWords={setWords}
              seed={seed}
              setSeed={setSeed}
              steps={steps}
              setSteps={setSteps}
              scale={scale}
              setScale={setScale}
            />
            <div className="flex flex-wrap gap-4 items-center">
              <label className="flex items-center gap-2 text-sm">
                <input type="checkbox" checked={enableCanon} onChange={e => setEnableCanon(e.target.checked)} />
                Enable canon mode
              </label>
            </div>
            {enableCanon && (
              <label className="block text-sm font-medium">Character canon JSON
                <textarea className="mt-1 w-full rounded-md border px-3 py-2 font-mono text-xs" rows={6} value={canonText} onChange={e => parseCanonText(e.target.value)} />
                {canonError && <p className="text-sm text-red-500">{canonError}</p>}
              </label>
            )}
            {characterMode === 'text' && !hasCharacterProfile && (
              <p className="text-xs text-orange-600">请先写一段角色设定，故事才能按人物真相展开。</p>
            )}
          </div>
        </div>

        <div className="rounded-2xl bg-white p-6 shadow space-y-4">
          <h2 className="text-xl font-semibold">Step 2 · 上传角色图并一键生成</h2>
          <div className="flex gap-4 text-sm">
            <label className="flex items-center gap-2">
              <input type="radio" value="text" checked={characterMode === 'text'} onChange={() => setCharacterMode('text')} />
              纯文字设定
            </label>
            <label className="flex items-center gap-2">
              <input type="radio" value="image" checked={characterMode === 'image'} onChange={() => setCharacterMode('image')} />
              按上传图片设定角色
            </label>
          </div>
          <label className="block text-sm font-medium">Negative prompt
            <input className="mt-1 w-full rounded-md border px-3 py-2" value={negativePrompt} onChange={e => setNegativePrompt(e.target.value)} />
          </label>
          <div className="grid gap-4 md:grid-cols-2">
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={useControlnet} onChange={e => setUseControlnet(e.target.checked)} />
              Use ControlNet
            </label>
            <label className="text-sm">Character priority
              <select className="mt-1 w-full rounded-md border px-3 py-2" value={characterPriority} onChange={e => setCharacterPriority(e.target.value as any)}>
                <option value="upload">Upload</option>
                <option value="text">Text</option>
                <option value="balanced">Balanced</option>
              </select>
            </label>
          </div>
          {useControlnet && (
            <div className="space-y-4">
              <label className="text-sm">Control type
                <select className="mt-1 w-full rounded-md border px-3 py-2" value={controlType} onChange={e => setControlType(e.target.value as any)}>
                  <option value="canny">Canny</option>
                  <option value="openpose">OpenPose</option>
                  <option value="depth">Depth</option>
                  <option value="lineart">Lineart</option>
                </select>
              </label>
              <label className="text-sm">Control strength ({controlStrength.toFixed(2)})
                <input className="mt-1 w-full" type="range" min={0.5} max={1.5} step={0.05} value={controlStrength} onChange={e => setControlStrength(parseFloat(e.target.value))} />
              </label>
              {controlType === 'canny' && (
                <div className="grid gap-4 md:grid-cols-2">
                  <label className="text-sm">Canny low
                    <input className="mt-1 w-full rounded-md border px-3 py-2" type="number" value={cannyLow} onChange={e => setCannyLow(parseInt(e.target.value || '100'))} />
                  </label>
                  <label className="text-sm">Canny high
                    <input className="mt-1 w-full rounded-md border px-3 py-2" type="number" value={cannyHigh} onChange={e => setCannyHigh(parseInt(e.target.value || '200'))} />
                  </label>
                </div>
              )}
              <div>
                <p className="text-sm font-medium mb-2">Reference image（先点击这里上传角色）</p>
                <Uploader onChange={handleControlImageChange} />
                {controlImage && (
                  <img
                    src={controlImage}
                    alt="Reference preview"
                    className="mt-2 w-full max-w-md rounded-lg border shadow-sm"
                  />
                )}
              </div>
            </div>
          )}
          {characterMode === 'image' && !hasReferenceImage && (
            <p className="text-xs text-orange-600">图片模式下必须上传角色参考图。</p>
          )}
          <div className="flex gap-4">
            <button
              className="rounded-lg bg-emerald-600 px-6 py-3 text-white text-base disabled:bg-emerald-300"
              disabled={!canGenerateStory || busy}
              onClick={handleFullGeneration}
            >{busy ? '生成中…' : '一键生成故事 + 图片'}</button>
          </div>
          {blueprint && (
            <div>
              <h3 className="text-sm font-semibold uppercase text-gray-500">Blueprint</h3>
              <p className="mt-2 rounded-md bg-gray-100 p-3 text-sm whitespace-pre-line">{blueprint}</p>
            </div>
          )}
          {pages.length > 0 && (
            <div className="space-y-4">
              <h3 className="text-sm font-semibold uppercase text-gray-500">Story & Images</h3>
              {pages.map((p, idx) => {
                const pageImage = pageImages[p.page]
                const isTitle = idx === 0 && p.text.length <= 30
              return (
                <div key={p.page} className="rounded-xl border bg-gray-50 p-4 text-sm space-y-3">
                  <p className={isTitle ? 'leading-relaxed text-lg font-semibold' : 'leading-relaxed'}>{p.text}</p>
                  {!isTitle && pageImage ? (
                    <figure className="rounded-lg overflow-hidden bg-white shadow">
                        <img
                          src={pageImage.src}
                          alt={pageImage.caption ?? `Page ${p.page}`}
                          className="w-full h-auto"
                        />
                        <figcaption className="px-3 py-2 text-xs text-gray-500">
                          {pageImage.caption ?? `Page ${p.page}`}
                        </figcaption>
                      </figure>
                    ) : !isTitle && imageStatus[p.page] === 'error' ? (
                      <p className="text-xs text-red-500">该段图片生成失败</p>
                    ) : !isTitle ? (
                      <p className="text-xs text-gray-400 italic">等待该段图片生成…</p>
                    ) : null}
                    {isTitle && pageImage && (
                      <p className="text-xs text-gray-500 italic">标题不生成图片</p>
                    )}
                  </div>
                )
              })}
            </div>
          )}
          {error && <p className="text-sm text-red-500">{error}</p>}
        </div>
      </div>
    </div>
  )
}
