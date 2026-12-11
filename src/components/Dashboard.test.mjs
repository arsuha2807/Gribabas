import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { computed, reactive, ref } from 'vue'
import { parse } from '@vue/compiler-sfc'

const source = readFileSync(new URL('./Dashboard.vue', import.meta.url), 'utf8')
const script = parse(source).descriptor.scriptSetup.content.replace(/^import .*$/gm, '')

function dashboard(prediction) {
  const props = reactive({ prediction })
  let reset
  const create = new Function('computed', 'ref', 'watch', 'defineProps', 'defineEmits', 'knowledgeThumbnail',
    `${script}\nreturn { focusedId, focusedObject, canFocus, stageImage, activeStage }`)
  const state = create(computed, ref, (get, callback) => { reset = callback; callback(get()) }, () => props, () => {}, value => value)
  return { ...state, replace(value) { props.prediction = value; reset(value) } }
}

function prediction() {
  return { mode: 'objects', image_size: [1000, 500], preview: 'original',
    stages: { original: 'original', annotated: 'all-boxes', edges: 'edges' },
    objects: [{ id: 1, bbox: [10, 20, 200, 300] }, { id: 2, bbox: [400, 50, 180, 250] }] }
}

test('one object uses original image so other drawn boxes cannot remain visible', () => {
  const d = dashboard(prediction())
  assert.equal(d.stageImage.value, 'all-boxes')
  d.focusedId.value = 2
  assert.equal(d.stageImage.value, 'original')
  assert.deepEqual(d.focusedObject.value.bbox, [400, 50, 180, 250])
  d.activeStage.value = 'edges'
  assert.equal(d.stageImage.value, 'edges')
  d.activeStage.value = 'annotated'
  d.focusedId.value = null
  assert.equal(d.stageImage.value, 'all-boxes')
  const saved = prediction()
  saved.stages = { annotated: 'saved-boxes' }
  d.replace(saved)
  d.focusedId.value = 1
  assert.equal(d.stageImage.value, 'original')
})

test('new analysis clears selection; saved results without image dimensions still work', () => {
  const d = dashboard(prediction())
  d.focusedId.value = 1
  const legacy = prediction()
  delete legacy.image_size
  d.replace(legacy)
  assert.equal(d.focusedId.value, null)
  assert.equal(d.canFocus.value, false)
  assert.equal(d.stageImage.value, 'all-boxes')
})
