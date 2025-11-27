import React, { useEffect, useMemo, useState } from 'react'
import Controls from './components/Controls'
import LoraTrainer from './components/LoraTrainer'
import { generateStory, generateImage, listLoras } from './lib/api'
import type { LoraListRes } from './lib/api'

const DEFAULT_STORY = '亚托克斯在符文大陆乱杀，整个符文之地都在他的暗裔屠刀之下颤抖。'
const DEFAULT_NEGATIVE_PROMPT = 'blurry, low quality, low resolution, pixelated, bad anatomy, deformed, disfigured, extra limbs, missing fingers, ugly, distorted face, wrong proportions, poorly drawn, out of frame, watermark, text, signature, logo, cropped, artifacts, noise, oversaturated, underexposed, foggy, haze, mist, smoky, low contrast, washed out, monochrome, abstract background, motion blur, soft focus, empty background, bokeh'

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
  const [words, setWords] = useState(35)
  const [seed, setSeed] = useState<number | undefined>(undefined)
  const [steps, setSteps] = useState(18)
  const [scale, setScale] = useState(3.5)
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
  const [characterMode, setCharacterMode] = useState<'image' | 'text'>('text')
  const [referenceImage, setReferenceImage] = useState<string | null>(null)
  type LoraOption = LoraListRes['items'][number]
  const [loraOptions, setLoraOptions] = useState<LoraOption[]>([])
  const [selectedLora, setSelectedLora] = useState<string>('')
  const [loraScale, setLoraScale] = useState(0.85)
  const [error, setError] = useState<string | null>(null)

  function handleReferenceImageChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) {
      setReferenceImage(null)
      return
    }
    const reader = new FileReader()
    reader.onloadend = () => {
      const result = reader.result
      if (typeof result === 'string') {
        setReferenceImage(result)
        setCharacterMode('image')
      }
    }
    reader.readAsDataURL(file)
  }

  function clearReferenceImage() {
    setReferenceImage(null)
  }

  const baseStoryReady = useMemo(
    () => inputText.trim().length > 0 && name.trim().length > 0,
    [inputText, name]
  )
  const hasCharacterProfile = characterProfile.trim().length > 0
  const characterSourceReady = useMemo(() => {
    return hasCharacterProfile
  }, [hasCharacterProfile])
  const canGenerateStory = baseStoryReady && characterSourceReady

  useEffect(() => {
    if (characterMode === 'image') {
      setEnableCanon(false)
      setCharacterCanon(undefined)
      setCanonText('')
    }
    if (characterMode === 'text') {
      setReferenceImage(null)
    }
  }, [characterMode])

  useEffect(() => {
    async function fetchLoras() {
      try {
        const res = await listLoras()
        setLoraOptions(res.items)
      } catch (err) {
        console.error('Failed to load lora list', err)
      }
    }
    fetchLoras()
  }, [])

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
        character_image_base64: null,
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
            reference_image_base64: characterMode === 'image' ? referenceImage ?? undefined : undefined,
            character_mode: characterMode,
            lora_name: selectedLora || undefined,
            lora_scale: selectedLora ? loraScale : 0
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
          <h2 className="text-xl font-semibold">Step 2 · 文字设定直接生成</h2>
          <label className="block text-sm font-medium">Negative prompt
            <input className="mt-1 w-full rounded-md border px-3 py-2" value={negativePrompt} onChange={e => setNegativePrompt(e.target.value)} />
          </label>
          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-2">
              <p className="text-sm font-medium">角色来源</p>
              <div className="flex items-center gap-4 text-sm">
                <label className="flex items-center gap-1">
                  <input
                    type="radio"
                    value="text"
                    checked={characterMode === 'text'}
                    onChange={() => setCharacterMode('text')}
                  />
                  仅文字蓝本
                </label>
                <label className="flex items-center gap-1">
                  <input
                    type="radio"
                    value="image"
                    checked={characterMode === 'image'}
                    onChange={() => setCharacterMode('image')}
                  />
                  参考图 + 蓝本
                </label>
              </div>
              <div className="space-y-2 rounded-lg border bg-gray-50 p-3">
                <label className="block text-xs font-medium text-gray-700">
                  上传参考图（启用 IP-Adapter，覆盖脸型/外观）
                  <input
                    type="file"
                    accept="image/*"
                    className="mt-1 block w-full text-xs"
                    onChange={handleReferenceImageChange}
                    disabled={busy}
                  />
                </label>
                {referenceImage ? (
                  <div className="flex items-start gap-3">
                    <img src={referenceImage} alt="reference" className="w-20 h-20 rounded object-cover border" />
                    <button
                      type="button"
                      className="text-xs text-red-600 underline"
                      onClick={clearReferenceImage}
                      disabled={busy}
                    >
                      移除参考图
                    </button>
                  </div>
                ) : (
                  <p className="text-xs text-gray-500">可选。如果未上传，IP-Adapter 不会启用。</p>
                )}
              </div>
            </div>
            <label className="text-sm">LoRA (可选)
              <select
                className="mt-1 w-full rounded-md border px-3 py-2"
                value={selectedLora}
                onChange={e => setSelectedLora(e.target.value)}
              >
                <option value="">不使用 LoRA</option>
                {loraOptions.map(item => (
                  <option key={item.name} value={item.name}>{item.name}</option>
                ))}
              </select>
            </label>
            <label className="text-sm">LoRA 强度 ({loraScale.toFixed(2)})
              <input
                className="mt-1 w-full"
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={loraScale}
                onChange={e => setLoraScale(parseFloat(e.target.value))}
                disabled={!selectedLora}
              />
            </label>
            {selectedLora && (
              <div className="rounded-lg border bg-gray-50 p-3 space-y-1">
                <p className="text-sm font-semibold">{selectedLora}</p>
                {loraOptions.find(l => l.name === selectedLora)?.trigger_token && (
                  <p className="text-xs text-gray-600">触发词：<span className="font-mono">{loraOptions.find(l => l.name === selectedLora)?.trigger_token}</span></p>
                )}
                {loraOptions.find(l => l.name === selectedLora)?.prompt && (
                  <p className="text-xs text-gray-600">描述：{loraOptions.find(l => l.name === selectedLora)?.prompt}</p>
                )}
                {loraOptions.find(l => l.name === selectedLora)?.created_at && (
                  <p className="text-2xs text-gray-400">创建：{loraOptions.find(l => l.name === selectedLora)?.created_at}</p>
                )}
                {loraOptions.find(l => l.name === selectedLora)?.preview_image_base64 ? (
                  <img
                    src={loraOptions.find(l => l.name === selectedLora)!.preview_image_base64}
                    alt={selectedLora}
                    className="w-full max-w-xs rounded-md border shadow-sm"
                  />
                ) : (
                  <p className="text-xs text-gray-400">无预览图</p>
                )}
              </div>
            )}
          </div>
          <div className="space-y-4" />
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
                      <figure className="rounded-lg overflow-hidden bg-white shadow max-w-3xl mx-auto">
                        <img
                          src={pageImage.src}
                          alt={pageImage.caption ?? `Page ${p.page}`}
                          className="w-full h-auto max-h-[640px] object-cover"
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
        <div className="rounded-2xl bg-white p-6 shadow space-y-4">
          <h2 className="text-xl font-semibold">Step 3 · 训练 LoRA（上传多张角色图）</h2>
          <p className="text-sm text-gray-600">准备至少 6-10 张同一角色的图，按需要调整步数与学习率，训练完成后可在上方选择使用。</p>
          <LoraTrainer
            onTrained={async name => {
              setSelectedLora(name)
              try {
                const res = await listLoras()
                setLoraOptions(res.items)
              } catch (err) {
                console.error('刷新 LoRA 列表失败', err)
              }
            }}
          />
        </div>
      </div>
    </div>
  )
}
