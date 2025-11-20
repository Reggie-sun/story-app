import React from 'react'

type Props = { images: { src: string; caption?: string }[] }

export default function ImageGrid({ images }: Props) {
  if (!images.length) return null
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
      {images.map((im, i) => (
        <figure key={i} className="rounded-xl overflow-hidden bg-white shadow">
          <img src={im.src} className="w-full h-auto" />
          {im.caption && <figcaption className="p-2 text-sm text-gray-600">{im.caption}</figcaption>}
        </figure>
      ))}
    </div>
  )
}
