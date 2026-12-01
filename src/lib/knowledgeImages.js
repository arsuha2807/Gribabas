// Standard Wikimedia thumbnail widths avoid downloading full-resolution originals.
export function knowledgeThumbnail(source, width = 500) {
  try {
    const url = new URL(source)
    if (!['upload.wikimedia.org', 'thumb.wikimedia.org'].includes(url.hostname)) return source
    const match = url.pathname.match(/^\/wikipedia\/commons\/(?:thumb\/)?([a-f0-9]\/[a-f0-9]{2}\/([^/]+))/i)
    if (!match) return source
    const filename = match[2]
    const suffix = /\.svg$/i.test(filename) ? '.png' : ''
    return `https://thumb.wikimedia.org/wikipedia/commons/thumb/${match[1]}/${width}px-${filename}${suffix}`
  } catch {
    return source
  }
}
