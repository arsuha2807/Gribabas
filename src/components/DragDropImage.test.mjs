import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { ref, computed } from 'vue'
import { parse } from '@vue/compiler-sfc'

const source = readFileSync(new URL('./DragDropImage.vue', import.meta.url), 'utf8')
const script = parse(source).descriptor.scriptSetup.content.replace(/^import .* from 'vue'\s*$/m, '')

function component(response) {
  const history = ref([])
  const timers = new Map()
  const events = []
  let unmount
  let nextTimer = 0
  const create = new Function('ref', 'computed', 'inject', 'onBeforeUnmount', 'defineEmits', 'fetch', 'setTimeout', 'clearTimeout', `${script}\nreturn { enter, leave, drop, analyze, isDragging, isLoading, currentImage, arcText, mode, error }`)
  const state = create(ref, computed, key => key === 'history' ? history : ref('mobilenet'), callback => { unmount = callback }, () => (...args) => events.push(args),
    async () => ({ ok: true, json: async () => response }),
    (callback, delay) => { const id = ++nextTimer; timers.set(id, { callback, delay }); return id },
    id => timers.delete(id))
  return { ...state, history, events, unmount: () => unmount(), timers, tick(delay) {
    for (const [id, timer] of [...timers]) if (timer.delay === delay) { timers.delete(id); timer.callback() }
  } }
}

test('dragging files swaps the cat; nested drag events do not reset it early', () => {
  const c = component()
  assert.equal(c.currentImage.value, '/popcat1.png')
  c.enter({ dataTransfer: { types: ['Files'] } })
  assert.equal(c.currentImage.value, '/popcat2.png')
  assert.match(c.arcText.value, /ждет гриб/)
  c.enter({ dataTransfer: { types: ['Files'] } })
  c.leave()
  assert.equal(c.isDragging.value, true)
  c.leave()
  assert.equal(c.currentImage.value, '/popcat1.png')
  c.unmount()
})

test('text drags do not activate the file drop state', () => {
  const c = component()
  c.enter({ dataTransfer: { types: ['text/plain'] } })
  assert.equal(c.isDragging.value, false)
  c.unmount()
})

test('analysis keeps the eating and result animations before navigation', async () => {
  const c = component({ success: true, preview: 'photo', objects: [{ result: 'Ядовитый' }], stages: { annotated: 'boxes' } })
  await c.analyze(new File(['image'], 'mushroom.jpg', { type: 'image/jpeg' }))
  assert.equal(c.currentImage.value, '/funny-cat-eating-chips.gif')
  assert.equal(c.isLoading.value, true)
  assert.equal(c.events.length, 0)
  const first = [...c.timers.values()][0]
  c.tick(first.delay)
  assert.equal(c.currentImage.value, '/poison.gif')
  assert.equal(c.events.length, 0)
  c.tick(2500)
  assert.equal(c.events[0][0], 'prediction')
  assert.equal(c.history.value.length, 1)
  c.unmount()
})

test('leaving the upload screen cancels delayed navigation', async () => {
  const c = component({ success: true, objects: [], stages: {} })
  await c.analyze(new File(['image'], 'mushroom.png', { type: 'image/png' }))
  c.unmount()
  assert.equal(c.timers.size, 0)
  assert.equal(c.events.length, 0)
})
