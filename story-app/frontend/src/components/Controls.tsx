import React from 'react'

type Props = {
  numPages: number
  setNumPages: (n: number) => void
  words: number
  setWords: (n: number) => void
  seed: number | undefined
  setSeed: (n: number | undefined) => void
  steps: number
  setSteps: (n: number) => void
  scale: number
  setScale: (n: number) => void
}

export default function Controls({ numPages, setNumPages, words, setWords, seed, setSeed, steps, setSteps, scale, setScale }: Props) {
  return (
    <div className="grid grid-cols-2 gap-4">
      <label className="flex flex-col text-sm">Pages
        <input className="mt-1 rounded-md border px-2 py-1" type="number" min={2} max={10} value={numPages} onChange={e => setNumPages(parseInt(e.target.value || '6'))} />
      </label>
      <label className="flex flex-col text-sm">Words/Page
        <input
          className="mt-1 rounded-md border px-2 py-1"
          type="number"
          min={10}
          max={50}
          step={1}
          value={words}
          onChange={e => setWords(parseInt(e.target.value || '35'))}
        />
      </label>
      <label className="flex flex-col text-sm">Seed (optional)
        <input className="mt-1 rounded-md border px-2 py-1" type="number" value={seed ?? ''} onChange={e => setSeed(e.target.value === '' ? undefined : parseInt(e.target.value))} />
      </label>
      <label className="flex flex-col text-sm">Steps
        <input className="mt-1 rounded-md border px-2 py-1" type="number" min={10} max={50} step={2} value={steps} onChange={e => setSteps(parseInt(e.target.value || '36'))} />
      </label>
      <label className="flex flex-col text-sm">CFG (1-20) <span className="text-xs text-gray-500">({scale.toFixed(1)})</span>
        <input className="mt-1 w-full" type="range" min={1} max={20} step={0.5} value={scale} onChange={e => setScale(parseFloat(e.target.value))} />
      </label>
    </div>
  )
}
