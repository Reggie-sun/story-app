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
  use_controlnet: boolean
  control_type: 'canny' | 'openpose' | 'depth' | 'lineart'
  control_strength: number
  canny_low: number
  canny_high: number
  character_priority: 'upload' | 'text' | 'balanced'
  control_image_base64?: string
  character_mode: 'text' | 'image'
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
