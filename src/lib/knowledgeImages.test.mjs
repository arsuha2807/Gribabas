import assert from 'node:assert/strict'
import { test } from 'node:test'
import { knowledgeThumbnail } from './knowledgeImages.js'

test('original and existing thumbnail resolve to the same small image', () => {
  const original = 'https://upload.wikimedia.org/wikipedia/commons/3/32/Mushroom.jpg'
  const thumbnail = 'https://upload.wikimedia.org/wikipedia/commons/thumb/3/32/Mushroom.jpg/250px-Mushroom.jpg'
  assert.equal(knowledgeThumbnail(original), 'https://thumb.wikimedia.org/wikipedia/commons/thumb/3/32/Mushroom.jpg/500px-Mushroom.jpg')
  assert.equal(knowledgeThumbnail(thumbnail), knowledgeThumbnail(original))
  assert.match(knowledgeThumbnail(original, 960), /960px-Mushroom.jpg$/)
})

test('preserves escaped filenames and handles SVG previews', () => {
  assert.match(knowledgeThumbnail('https://upload.wikimedia.org/wikipedia/commons/9/9c/P%C3%B5hja.JPG'), /500px-P%C3%B5hja.JPG$/)
  assert.match(knowledgeThumbnail('https://upload.wikimedia.org/wikipedia/commons/6/65/Placeholder.svg'), /500px-Placeholder.svg.png$/)
  assert.equal(knowledgeThumbnail('/local.webp'), '/local.webp')
  assert.equal(knowledgeThumbnail('https://example.com/photo.jpg'), 'https://example.com/photo.jpg')
})
