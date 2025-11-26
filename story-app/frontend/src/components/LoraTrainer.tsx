import React, { useEffect, useState, DragEvent } from 'react'
import { trainLora, listLoras } from '../lib/api'

type Props = {
  onTrained: (name: string) => void
}

async function filesToDataUrls(list: FileList): Promise<string[]> {
  const tasks = Array.from(list).map(
    file =>
      new Promise<string>((resolve, reject) => {
        const reader = new FileReader()
        reader.onload = () => {
          if (typeof reader.result === 'string') {
            resolve(reader.result)
          } else {
            reject(new Error('无法读取文件'))
          }
        }
        reader.onerror = () => reject(reader.error ?? new Error('读取文件失败'))
        reader.readAsDataURL(file)
      })
  )
  return Promise.all(tasks)
}

export default function LoraTrainer({ onTrained }: Props) {
  const [name, setName] = useState('')
  const [prompt, setPrompt] = useState('')
  const [images, setImages] = useState<string[]>([])
  const [numSteps, setNumSteps] = useState(160)
  const [learningRate, setLearningRate] = useState(0.0001)
  const [rank, setRank] = useState(8)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [triggerToken, setTriggerToken] = useState<string | null>(null)
  const [history, setHistory] = useState<{ name: string; preview?: string; trigger?: string }[]>([])

  async function refreshHistory() {
    try {
      const res = await listLoras()
      setHistory(
        res.items.map(item => ({
          name: item.name,
          preview: item.preview_image_base64,
          trigger: item.trigger_token
        }))
      )
    } catch (err) {
      console.error('加载 LoRA 列表失败', err)
    }
  }

  useEffect(() => {
    refreshHistory()
  }, [])

  async function handleFileChange(list: FileList | null) {
    if (!list || list.length === 0) {
      return
    }
    setError(null)
    const urls = await filesToDataUrls(list)
    setImages(prev => [...prev, ...urls])
  }

  async function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    if (!e.dataTransfer.files || e.dataTransfer.files.length === 0) return
    await handleFileChange(e.dataTransfer.files)
  }

  async function handleTrain() {
    if (!name.trim()) {
      setError('请先填写角色名称')
      return
    }
    if (!images.length) {
      setError('请至少上传 1 张训练图片')
      return
    }
    setBusy(true)
    setError(null)
    setMessage(null)
    setPreview(null)
    setTriggerToken(null)
    try {
      const res = await trainLora({
        name: name.trim(),
        prompt: prompt.trim() || 'a portrait',
        images,
        num_steps: numSteps,
        learning_rate: learningRate,
        rank,
        batch_size: 1
      })
      setMessage(res.message)
      if (res.preview_image_base64) {
        setPreview(res.preview_image_base64)
      }
      if (res.trigger_token) {
        setTriggerToken(res.trigger_token)
      }
      onTrained(res.name)
      refreshHistory()
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setError(msg)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-3">
      <div className="grid gap-3 md:grid-cols-2">
        <label className="text-sm">角色名称（触发词）
          <input
            className="mt-1 w-full rounded-md border px-3 py-2"
            placeholder="例如：小红、未来骑士"
            value={name}
            onChange={e => setName(e.target.value)}
          />
        </label>
        <label className="text-sm">角色描述
          <input
            className="mt-1 w-full rounded-md border px-3 py-2"
            placeholder="简要描述角色的外观、服饰、性格等"
            value={prompt}
            onChange={e => setPrompt(e.target.value)}
          />
        </label>
        <label className="text-sm">步数
          <input className="mt-1 w-full rounded-md border px-3 py-2" type="number" min={10} max={2000} value={numSteps} onChange={e => setNumSteps(parseInt(e.target.value || '160'))} />
        </label>
        <label className="text-sm">学习率
          <input className="mt-1 w-full rounded-md border px-3 py-2" type="number" step="0.00005" min="0.00001" max="0.01" value={learningRate} onChange={e => setLearningRate(parseFloat(e.target.value || '0.0001'))} />
        </label>
        <label className="text-sm">Rank
          <input className="mt-1 w-full rounded-md border px-3 py-2" type="number" min={2} max={64} value={rank} onChange={e => setRank(parseInt(e.target.value || '8'))} />
        </label>
      </div>
      <div className="space-y-2">
        <label className="text-sm font-medium">上传训练图片（支持一次多选、拖拽，多次添加会累积）
          <input
            className="mt-1 block w-full text-sm"
            type="file"
            accept="image/*"
            multiple
            onChange={e => handleFileChange(e.target.files)}
          />
        </label>
        <div
          className="mt-2 w-full rounded-md border border-dashed border-gray-300 bg-gray-50 p-4 text-center text-xs text-gray-600"
          onDragOver={e => e.preventDefault()}
          onDrop={handleDrop}
        >
          拖拽多张图片到这里，或上面文件选择器中一次选多个
        </div>
        {images.length > 0 && (
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs text-gray-600">
              <span>已添加 {images.length} 张</span>
              <button
                type="button"
                className="text-red-500 hover:underline"
                onClick={() => setImages([])}
              >
                清空
              </button>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {images.slice(0, 9).map((img, idx) => (
                <img key={idx} src={img} className="aspect-square w-full rounded-md border object-cover" />
              ))}
              {images.length > 9 && (
                <div className="flex items-center justify-center rounded-md border bg-gray-50 text-xs text-gray-600">
                  +{images.length - 9} 更多
                </div>
              )}
            </div>
          </div>
        )}
      </div>
      <div className="flex gap-3">
        <button
          className="rounded-lg bg-indigo-600 px-5 py-2 text-white disabled:bg-indigo-300"
          onClick={handleTrain}
          disabled={busy || !images.length}
        >
          {busy ? '训练中…' : '开始训练 LoRA'}
        </button>
        <span className="text-xs text-gray-500 self-center">训练会占用 GPU，步数越高时间越长</span>
      </div>
      {message && <p className="text-sm text-emerald-600">{message}</p>}
      {triggerToken && (
        <p className="text-xs text-gray-600">触发词：<span className="font-mono">{triggerToken}</span></p>
      )}
      {preview && (
        <div className="space-y-1">
          <p className="text-xs text-gray-600">训练预览：</p>
          <img src={preview} alt="LoRA preview" className="w-full max-w-md rounded-md border shadow-sm" />
        </div>
      )}
      {error && <p className="text-sm text-red-500">{error}</p>}
      {history.length > 0 && (
        <div className="space-y-2">
          <p className="text-sm font-medium text-gray-700">已训练 LoRA</p>
          <div className="grid gap-3 md:grid-cols-3">
            {history.map(item => (
              <div key={item.name} className="rounded-lg border bg-white p-3 shadow-sm space-y-2">
                <div className="text-sm font-semibold">{item.name}</div>
                {item.trigger && (
                  <div className="text-xs text-gray-600">触发词：<span className="font-mono">{item.trigger}</span></div>
                )}
                {item.preview ? (
                  <img src={item.preview} alt={item.name} className="w-full rounded-md border object-cover" />
                ) : (
                  <div className="text-xs text-gray-400 italic">无预览图</div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
