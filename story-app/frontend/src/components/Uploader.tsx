import React, { useRef, useState } from 'react'

type Props = {
  onChange: (dataUrl?: string) => void
}

export default function Uploader({ onChange }: Props) {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [preview, setPreview] = useState<string | undefined>(undefined)

  async function handleFile(file: File) {
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : undefined
      setPreview(dataUrl)
      onChange(dataUrl)
    }
    reader.readAsDataURL(file)
  }

  function onClear() {
    setPreview(undefined)
    onChange(undefined)
    if (inputRef.current) {
      inputRef.current.value = ''
    }
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2">
        <input ref={inputRef} type="file" accept="image/*" onChange={e => {
          const file = e.target.files?.[0]
          if (file) handleFile(file)
        }} />
        {preview && <button className="text-sm text-red-500" onClick={onClear}>Clear</button>}
      </div>
      {preview && (
        <img src={preview} className="w-full max-w-xs rounded-lg border" />
      )}
    </div>
  )
}
