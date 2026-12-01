<script setup>
import { ref, computed, onMounted, watch } from 'vue'
import { knowledgeThumbnail } from '../lib/knowledgeImages.js'

const mushrooms = ref([])
const props = defineProps({ initialSearch: { type: String, default: '' } })
const loading = ref(true)
const search = ref(props.initialSearch)
watch(() => props.initialSearch, value => { search.value = value })
const filter = ref('all')
const selected = ref(null)
const error = ref('')

onMounted(async () => {
  try {
    const res = await fetch('/mushrooms.json')
    if (!res.ok) throw new Error('Не удалось загрузить справочник. Обновите страницу.')
    mushrooms.value = await res.json()
  } catch {
    error.value = 'Не удалось загрузить справочник. Обновите страницу.'
  } finally {
    loading.value = false
  }
})

function imageError(event) {
  const image = event.target
  image.removeAttribute('srcset')
  image.onerror = null
  if (!image.src.endsWith('/mushroom-placeholder.svg')) image.src = '/mushroom-placeholder.svg'
}

const filtered = computed(() => {
  return mushrooms.value.filter(m => {
    const matchesSearch =
      m.russian_name.toLowerCase().includes(search.value.toLowerCase()) ||
      m.latin_name.toLowerCase().includes(search.value.toLowerCase())

    const matchesFilter =
      filter.value === 'all' ||
      m.edible === filter.value

    return matchesSearch && matchesFilter
  })
})

const getBadgeClass = (edible) => {
  switch (edible) {
    case 'Съедобный': return 'good'
    case 'Несъедобный': return 'inedible'
    case 'Ядовитый': return 'poison'
    default: return 'unknown'
  }
}
</script>

<template>
  <div class="knowledge-base">
    <div class="kb-controls">
      <input v-model="search" placeholder="Поиск..." aria-label="Поиск грибов" class="kb-search" />
      <select v-model="filter" aria-label="Категория грибов" class="kb-select">
        <option value="all">Все</option>
        <option value="Съедобный">Съедобные</option>
        <option value="Несъедобный">Несъедобные</option>
        <option value="Ядовитый">Ядовитые</option>
        <option value="Неизвестно">Неизвестные</option>
      </select>
    </div>

    <p v-if="error" class="cv-error" role="alert">{{ error }}</p>
    <div v-if="loading" class="grid">
      <div v-for="i in 8" :key="i" class="skeleton-card" />
    </div>

    <div v-else class="grid">
      <div
        v-for="(m, index) in filtered"
        :key="m.latin_name"
        class="mushroom-card"
        @click="selected = m"
        role="button"
        tabindex="0"
        @keydown.enter="selected = m"
        @keydown.space.prevent="selected = m"
      >
        <img
          :src="knowledgeThumbnail(m.image)"
          :srcset="`${knowledgeThumbnail(m.image, 330)} 330w, ${knowledgeThumbnail(m.image)} 500w`"
          sizes="(max-width: 640px) calc(100vw - 32px), (max-width: 1024px) 45vw, 400px"
          :alt="m.russian_name"
          :loading="index < 6 ? 'eager' : 'lazy'"
          :fetchpriority="index < 3 ? 'high' : 'auto'"
          decoding="async" width="500" height="360"
          class="card-image" @error="imageError"
        />
        <div class="card-content">
          <h2>{{ m.russian_name }}</h2>
          <p class="latin-name">{{ m.latin_name }}</p>
          <span :class="['badge', getBadgeClass(m.edible)]">
            {{ m.edible }}
          </span>
        </div>
      </div>
    </div>

    <div v-if="selected" class="modal" @click.self="selected = null">
      <div class="modal-content">
        <img :src="knowledgeThumbnail(selected.image, 960)" :alt="selected.russian_name" decoding="async" class="modal-image" @error="imageError" />
        <div class="modal-info">
          <button class="close-modal" aria-label="Закрыть карточку" @click="selected = null">Закрыть</button>
          <h1>{{ selected.russian_name }}</h1>
          <h3>{{ selected.latin_name }}</h3>
          <div class="info-box">
            <div>🍄 {{ selected.edible }}</div>
            <div>🌲 {{ selected.habitat }}</div>
          </div>
          <p>{{ selected.summary }}</p>
          <a :href="selected.wiki" target="_blank" class="wiki-btn">Wikipedia</a>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.knowledge-base { --kb-card: #e4e4ea; --kb-border: #bfc0cb; --kb-text: #202029; --kb-muted: #555560; }
:global(html.dark .knowledge-base) { --kb-card: #202129; --kb-border: #454650; --kb-text: #f4f4f5; --kb-muted: #c1c1cc; }
.kb-controls { display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 24px; }
.close-modal { display: block; margin: 0 0 16px auto; padding: 8px 14px; border: 1px solid #6b7280; border-radius: 8px; color: white; cursor: pointer; }

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(280px, 100%), 1fr));
  gap: 24px;
}

.mushroom-card {
  border-radius: 28px;
  overflow: hidden;
  cursor: pointer;
  background: var(--kb-card);
  backdrop-filter: blur(20px);
  border: 1px solid var(--kb-border);
  transition: transform .4s ease;
}

.mushroom-card:hover {
  transform: rotateX(6deg) rotateY(-6deg) translateY(-8px);
}

.card-image {
  display: block;
  background: #d9d9e0;
  width: 100%;
  height: 240px;
  object-fit: cover;
}

.card-content {
  padding: 20px;
  color: var(--kb-text);
}

.card-content h2 {
  font-size: 1.4rem;
  margin-bottom: 0.2rem;
  font-weight: 700;
  color: var(--kb-text);
}

.latin-name {
  font-style: italic;
  opacity: 0.8;
  color: var(--kb-muted);
  margin-bottom: 0.5rem;
}

.badge {
  display: inline-block;
  margin-top: 12px;
  padding: 8px 14px;
  border-radius: 999px;
  font-weight: 700;
  background: rgba(0,0,0,0.4); 
}

.good {
  background: rgba(34,197,94,.2);
  color: #166534;
}

.inedible {
  background: rgba(245,158,11,.2);
  color: #854d0e;
}

.poison {
  background: rgba(239,68,68,.2);
  color: #991b1b;
}

.unknown {
  background: rgba(156,163,175,.2);
  color: #4b5563;
}

.modal {
  position: fixed;
  inset: 0;
  background: rgba(0,0,0,.7);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 40px;
  z-index: 999;
}

.modal-content {
  max-height: 90vh;
  overflow-y: auto;
  width: 100%;
  max-width: 1200px;
  border-radius: 32px;
  overflow: hidden;
  overflow-y: auto;
  background: #111827;
  display: grid;
  grid-template-columns: 480px 1fr;
}

.modal-image {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.modal-info {
  padding: 40px;
  color: white;
}

.modal-info h1 {
  font-size: 2rem;
  margin-bottom: 0.5rem;
}

.modal-info h3 {
  font-style: italic;
  opacity: 0.7;
  margin-bottom: 1rem;
}

.info-box {
  margin: 24px 0;
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
}

.info-box div {
  padding: 12px 18px;
  border-radius: 18px;
  background: rgba(255,255,255,.08);
}

.wiki-btn {
  display: inline-block;
  margin-top: 24px;
  padding: 14px 20px;
  border-radius: 18px;
  background: linear-gradient(180deg, #ff6b7d, #d62839);
  color: white;
  text-decoration: none;
  font-weight: 700;
}

.kb-search,
.kb-select {

  height: 58px;

  padding: 0 20px;

  border-radius: 999px;

  border: 1px solid var(--kb-border);

  outline: none;

  background: var(--kb-card);

  color: var(--kb-text);

  font-size: 16px;

  backdrop-filter: blur(20px);
}

.kb-search::placeholder {

  color: var(--kb-muted);
}

:global(html.dark .knowledge-base .good) { color: #86efac; }
:global(html.dark .knowledge-base .inedible) { color: #fcd34d; }
:global(html.dark .knowledge-base .poison) { color: #fca5a5; }
:global(html.dark .knowledge-base .unknown) { color: #d1d5db; }

@media (max-width: 800px) {
  .modal { padding: 16px; }
  .modal-content { grid-template-columns: 1fr; }
  .modal-image { max-height: 300px; }
  .modal-info { padding: 24px; }
  .kb-search, .kb-select { max-width: 100%; }
}

.kb-select option {

  background: #111827;

  color: white;
}

html:not(.dark) .kb-select option {

  background: white;

  color: #111827;
}

.skeleton-card {
  height: 360px;
  border-radius: 28px;
  background: linear-gradient(90deg, rgba(255,255,255,.06), rgba(255,255,255,.12), rgba(255,255,255,.06));
  background-size: 200% 100%;
  animation: skeleton 1.2s infinite;
}

@keyframes skeleton {
  0% { background-position: 200% 0; }
  100% { background-position: -200% 0; }
}

.kb-select option {

  background: #111827;

  color: white;
}

html:not(.dark) .kb-select option {

  background: white;

  color: #111827;
}
</style>
