export type StoryReq = {
  character_name: string
  input_text: string
  num_pages: number
  target_words: number
  character_image_base64?: string | null
  enable_canon_mode: boolean
  character_canon?: Record<string, any>
}

export type StoryRes = {
  pages: { page: number; text: string }[]
  raw: string
  image_blueprint?: string
  appearance_refs?: Record<string, string[]>
}

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL && import.meta.env.VITE_API_BASE_URL.trim().replace(/\/$/, '')) || '/api'
const STORY_ENDPOINT = `${API_BASE}/story/generate`
const IMAGE_ENDPOINT = `${API_BASE}/image/generate`
const LORA_TRAIN_ENDPOINT = `${API_BASE}/lora/train`
const LORA_LIST_ENDPOINT = `${API_BASE}/lora/list`

export async function generateStory(req: StoryReq): Promise<StoryRes> {
  const r = await fetch(STORY_ENDPOINT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req)
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export type ImageReq = {
  scene_text: string
  character_blueprint: string
  negative_prompt?: string
  seed?: number
  guidance_scale: number
  steps: number
  enable_canon_mode: boolean
  character_canon?: Record<string, any>
  character_mode: 'text' | 'image'
  reference_image_base64?: string
  lora_name?: string
  lora_scale?: number
}

export async function generateImage(req: ImageReq) {
  const r = await fetch(IMAGE_ENDPOINT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req)
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json() as Promise<{ image_base64: string; seed: number }>
}

export type LoraTrainReq = {
  name: string
  prompt: string
  images: string[]
  captions?: string[]
  resolution?: number
  num_steps?: number
  learning_rate?: number
  rank?: number
  batch_size?: number
  seed?: number
}

export type LoraTrainRes = {
  name: string
  path: string
  steps: number
  preview_image_base64?: string
  message: string
  trigger_token: string
  prompt?: string
  created_at?: string
}

export type LoraListRes = {
  items: { name: string; path: string; trigger_token?: string; preview_image_base64?: string; prompt?: string; created_at?: string }[]
}

export async function trainLora(req: LoraTrainReq): Promise<LoraTrainRes> {
  const r = await fetch(LORA_TRAIN_ENDPOINT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req)
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function listLoras(): Promise<LoraListRes> {
  const r = await fetch(LORA_LIST_ENDPOINT)
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}
