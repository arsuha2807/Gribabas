<script setup>
import { inject, ref, watch } from 'vue'
import Dashboard from './Dashboard.vue'

const history = inject('history')
const selected = ref(null)
watch(selected, () => window.scrollTo({ top: 0, behavior: 'instant' }))
defineEmits(['new-analysis', 'show-knowledge'])
</script>

<template>
  <section v-if="!selected" class="history-page">
    <div class="history-heading"><h1>История анализов</h1><button class="cv-secondary" @click="$emit('new-analysis')">Новое фото</button></div>
    <p class="cv-muted">Последние 20 анализов в этом сеансе. После обновления страницы история очищается.</p>
    <p v-if="!history.length" class="history-empty">Пока нет сохранённых анализов.</p>
    <div class="history-grid">
      <button v-for="item in history" :key="item.id" class="history-item" @click="selected = item">
        <img :src="item.preview" alt="Фотография анализа" />
        <span class="history-item-info"><strong>{{ item.result.mode === 'objects' ? 'Объектов: ' + item.result.count : item.result.objects?.[0]?.species_guess?.russian_name || item.result.result }}</strong><span>{{ item.result.model }}</span><time>{{ item.date }}</time></span>
      </button>
    </div>
  </section>
  <section v-else>
    <button class="cv-secondary" @click="selected = null">К истории</button>
    <Dashboard :prediction="selected.result" @new-analysis="$emit('new-analysis')" @show-knowledge="$emit('show-knowledge', $event)" />
  </section>
</template>

<style scoped>
.history-heading { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin: 8px 0 8px; }
h1 { font-size: clamp(24px, 4vw, 30px); font-weight: 650; margin: 0; }
.history-empty { padding: 32px 0; }
.history-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); gap: 16px; margin-top: 24px; }
.history-item { display: flex; align-items: center; gap: 16px; width: 100%; text-align: left; padding: 16px; background: var(--cv-surface); border: 1px solid var(--cv-border); border-radius: 12px; cursor: pointer; color: var(--cv-text); }
.history-item:hover { border-color: var(--cv-accent); }
.history-item img { width: 96px; height: 96px; object-fit: cover; border-radius: 8px; }
.history-item-info { display: flex; flex-direction: column; gap: 6px; }
strong { font-size: 16px; font-weight: 600; }
.history-item-info span, time { font-size: 14px; color: var(--cv-muted); }
</style>
