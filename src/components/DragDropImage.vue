<script setup>
import { computed, inject, onBeforeUnmount, ref } from 'vue'

const emit = defineEmits(['prediction'])
const history = inject('history')
const selectedModel = inject('selectedModel', ref('mobilenet'))
const mode = ref('objects')
const input = ref(null)
const isDragging = ref(false)
const isLoading = ref(false)
const currentImage = ref('/popcat1.png')
const error = ref('')
let dragDepth = 0
let controller
const timers = new Set()

const arcText = computed(() => {
  if (isDragging.value) return ' 🍄 Грибабас ждет гриб! 🍄 '
  if (isLoading.value) {
    if (currentImage.value === '/eat.gif') return ' 🍄 Грибабасу понравилось! 🍄 '
    if (currentImage.value === '/poison.gif') return ' 🍄 Грибабас отравился! 🍄 '
    if (currentImage.value === '/noteat.jpg') return ' 🍄 Грибабасу не понравилось! 🍄 '
    return ' 🍄 Грибабас жует... 🍄 '
  }
  return 'Перенеси сюда фото гриба! 🍄 '
})

function later(callback, delay) {
  const timer = setTimeout(() => { timers.delete(timer); callback() }, delay)
  timers.add(timer)
}

onBeforeUnmount(() => {
  controller?.abort()
  timers.forEach(clearTimeout)
})

function enter(event) {
  if (isLoading.value || !Array.from(event.dataTransfer.types).includes('Files')) return
  dragDepth++
  isDragging.value = true
  currentImage.value = '/popcat2.png'
}

function leave() {
  dragDepth = Math.max(0, dragDepth - 1)
  if (dragDepth === 0) {
    isDragging.value = false
    if (!isLoading.value) currentImage.value = '/popcat1.png'
  }
}

function drop(event) {
  dragDepth = 0
  isDragging.value = false
  if (!isLoading.value) currentImage.value = '/popcat1.png'
  analyze(event.dataTransfer.files[0])
}

async function analyze(file) {
  if (!file || isLoading.value) return
  error.value = ''
  if (file.size > 10 * 1024 * 1024) {
    error.value = 'Максимальный размер файла — 10 МБ.'
    return
  }
  if (!/\.(jpe?g|png|webp)$/i.test(file.name)) {
    error.value = 'Выберите фотографию JPEG, PNG или WebP.'
    return
  }
  isLoading.value = true
  currentImage.value = '/funny-cat-eating-chips.gif'
  const startTime = Date.now()
  controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 120000)
  const form = new FormData()
  form.append('file', file)
  form.append('model_name', selectedModel.value)
  form.append('mode', mode.value)
  try {
    const response = await fetch('/api/predict', { method: 'POST', body: form, signal: controller.signal })
    const data = await response.json()
    if (!response.ok || !data.success) {
      throw new Error(typeof data.detail === 'string' ? data.detail : data.error || 'Не удалось выполнить анализ.')
    }
    const { stages, ...record } = data
    history.value.unshift({
      id: crypto.randomUUID(), preview: data.preview, date: new Date().toLocaleString('ru-RU'),
      result: { ...record, stages: stages?.annotated ? { annotated: stages.annotated } : undefined },
    })
    history.value.splice(20)
    const results = data.objects.map(object => object.result)
    const gif = results.includes('Ядовитый') ? '/poison.gif'
      : results.includes('Несъедобный') || !results.length ? '/noteat.jpg' : '/eat.gif'
    later(() => {
      currentImage.value = gif
      later(() => emit('prediction', data), 2500)
    }, Math.max(0, 3000 - (Date.now() - startTime)))
  } catch (cause) {
    error.value = cause.name === 'AbortError'
      ? 'Сервер не ответил за две минуты. Попробуйте ещё раз.'
      : cause instanceof TypeError || cause instanceof SyntaxError
        ? 'Сервер пока недоступен. Дождитесь загрузки моделей в окне запуска и повторите попытку.'
        : cause.message
    isLoading.value = false
    currentImage.value = '/popcat1.png'
  } finally {
    clearTimeout(timeout)
    if (input.value) input.value.value = ''
  }
}
</script>

<template>
  <section class="upload-page" :aria-busy="isLoading">
    <h1 class="sr-only">Грибабас — анализ фотографии грибов</h1>
    <div class="circle-stage">
      <div class="circle-wrap" :class="{ dragging: isDragging }" @dragenter.prevent="enter" @dragover.prevent @dragleave.prevent="leave" @drop.prevent="drop">
        <div class="circle-glow" aria-hidden="true"></div>
        <div class="text-rotation" aria-hidden="true">
          <svg viewBox="0 0 500 500" class="rotating-svg">
            <defs><path id="circlePath" d="M 250,20 A 230,230 0 1,1 249.9,20" fill="none" /></defs>
            <text class="circle-text" font-weight="800" font-size="16" font-family="Arial, sans-serif">
              <textPath v-for="offset in ['0%', '25%', '50%', '75%']" :key="offset" href="#circlePath" :startOffset="offset">{{ arcText }}</textPath>
            </text>
          </svg>
        </div>
        <button class="circle-photo" :disabled="isLoading" aria-label="Выбрать фотографию грибов" @click="input.click()">
          <img :src="currentImage" alt="Кот Грибабас" draggable="false" />
        </button>
      </div>
    </div>
    <p v-if="error" class="cv-error" role="alert">{{ error }}</p>
    <div class="upload-options">
      <fieldset :disabled="isLoading">
        <legend>Режим анализа</legend>
        <label><input v-model="mode" type="radio" value="objects" name="mode" /> Найти грибы автоматически</label>
        <label><input v-model="mode" type="radio" value="single" name="mode" /> Классифицировать целое фото</label>
      </fieldset>
      <p>Перетащите фотографию в круг или нажмите на него. JPEG, PNG или WebP, до 10 МБ.</p>
      <p v-if="mode === 'objects'">Обычная фотография в лесу или дома. Грибабас сам найдёт грибы и оценит каждый найденный объект.</p>
      <p v-else>Модель оценит всю фотографию без поиска отдельных грибов.</p>
      <p class="cv-muted">Учебный проект. Ответ модели не подтверждает безопасность гриба.</p>
    </div>
    <input ref="input" type="file" accept="image/jpeg,image/png,image/webp" class="sr-only" tabindex="-1" aria-label="Файл фотографии" :disabled="isLoading" @change="analyze($event.target.files[0])" />
  </section>
</template>

<style scoped>
.upload-page { margin: 0 auto 32px; }
.circle-stage { min-height: 78vh; display: flex; justify-content: center; align-items: center; }
.circle-wrap { position: relative; width: min(520px, 100%); aspect-ratio: 1; display: flex; align-items: center; justify-content: center; }
.circle-glow { position: absolute; inset: 6%; border-radius: 50%; background: linear-gradient(135deg, #fb923c, #ef4444); filter: blur(50px); opacity: .4; transition: opacity .5s; pointer-events: none; }
.circle-wrap:hover .circle-glow, .circle-wrap.dragging .circle-glow { opacity: .7; }
.text-rotation { position: absolute; inset: 0; pointer-events: none; animation: rotateCircle 20s linear infinite; transform-origin: 50% 50%; will-change: transform; }
.rotating-svg { width: 100%; height: 100%; overflow: visible; }
.circle-text { fill: var(--cv-text); letter-spacing: 1px; text-transform: uppercase; word-spacing: 4px; }
.circle-photo { position: relative; width: 80.77%; aspect-ratio: 1; border-radius: 50%; overflow: hidden; display: flex; align-items: center; justify-content: center; backdrop-filter: blur(24px); border: 1px solid var(--cv-border); background: rgba(255,255,255,.05); box-shadow: 0 25px 50px -12px rgba(0,0,0,.25); cursor: pointer; padding: 0; transition: transform .5s, border-color .5s, box-shadow .5s; }
.circle-photo img { width: 100%; height: 100%; object-fit: cover; pointer-events: none; user-select: none; }
.circle-photo:disabled { opacity: 1; cursor: wait; }
.dragging .circle-photo { transform: scale(1.05); border-color: #fb923c; box-shadow: 0 20px 50px rgba(249,115,22,.35); }
.upload-options { max-width: 760px; margin: 0 auto; text-align: center; }
fieldset { border: 0; margin-bottom: 16px; padding: 0; display: flex; flex-wrap: wrap; justify-content: center; gap: 12px 24px; }
legend { font-size: 14px; margin-bottom: 10px; color: var(--cv-muted); }
label { display: inline-flex; align-items: center; gap: 8px; cursor: pointer; font-size: 14px; }
input[type=radio] { accent-color: var(--cv-accent); width: 16px; height: 16px; }
.upload-options p { font-size: 14px; line-height: 1.6; margin: 8px 0 0; color: var(--cv-muted); }
@keyframes rotateCircle { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
@media (max-width: 560px) { .circle-stage { min-height: 58vh; } }
@media (prefers-reduced-motion: reduce) { .text-rotation { animation-duration: 60s; } }
</style>
