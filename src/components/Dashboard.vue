<script setup>
import { computed, ref, watch } from 'vue'
import { knowledgeThumbnail } from '../lib/knowledgeImages.js'

const props = defineProps({ prediction: Object, showNew: { type: Boolean, default: true } })
defineEmits(['new-analysis', 'show-knowledge'])
const activeStage = ref('annotated')
const focusedId = ref(null)
const stageInfo = {
  annotated: ['Объекты', 'Номера рамок соответствуют карточкам справа. Показаны автоматические находки детектора.'],
  original: ['Оригинал', 'Исходная фотография с учётом её поворота.'],
  edges: ['Границы', 'Общие границы фотографии. Для сравнения видов отдельная маска контуров вычисляется внутри каждого найденного фрагмента.'],
}
const probabilities = [['edible', 'Съедобный'], ['inedible', 'Несъедобный'], ['poisonous', 'Ядовитый']]
function imageError(event) {
  if (!event.target.src.endsWith('/mushroom-placeholder.svg')) event.target.src = '/mushroom-placeholder.svg'
}
const stages = computed(() => Object.keys(stageInfo).filter(key => props.prediction?.stages?.[key]))
const canFocus = computed(() => props.prediction?.mode === 'objects' && props.prediction?.image_size?.length === 2)
const focusedObject = computed(() => canFocus.value ? props.prediction?.objects?.find(object => object.id === focusedId.value) : null)
const stageImage = computed(() => activeStage.value === 'annotated' && focusedObject.value
  ? props.prediction.stages?.original || props.prediction.preview
  : props.prediction?.stages?.[activeStage.value] || props.prediction?.preview)
watch(() => props.prediction, value => {
  focusedId.value = null
  activeStage.value = value?.stages?.annotated ? 'annotated' : 'original'
}, { immediate: true })
</script>

<template>
  <section v-if="prediction" class="analysis-page">
    <div class="analysis-heading">
      <div><h1>{{ prediction.mode === 'objects' ? 'Результаты поиска грибов' : 'Результат классификации' }}</h1><p class="cv-muted">{{ prediction.mode === 'objects' ? `Поиск: ${prediction.detector || 'детектор'} · оценка съедобности: ${prediction.model}` : prediction.model + ' · Целая фотография' }}</p></div>
      <button v-if="showNew" class="cv-secondary" @click="$emit('new-analysis')">Новое фото</button>
    </div>
    <p v-for="warning in prediction.warnings" :key="warning" class="cv-notice" role="status">{{ warning }}</p>
    <div class="analysis-layout">
      <div class="analysis-evidence">
        <div class="evidence-panel">
          <div class="evidence-heading"><h2>{{ prediction.mode === 'objects' ? 'Выделенные объекты' : 'Загруженное фото' }}</h2><span v-if="prediction.mode === 'objects'" class="object-count">{{ prediction.count }} <small>найдено</small></span></div>
          <div v-if="stages.length > 1" class="stage-tabs" aria-label="Этап обработки">
            <button v-for="stage in stages" :key="stage" :aria-pressed="activeStage === stage" :class="{ active: activeStage === stage }" @click="activeStage = stage">{{ stageInfo[stage][0] }}</button>
          </div>
          <label v-if="canFocus && prediction.objects.length" class="object-focus">Показать рамки
            <select v-model="focusedId" @change="activeStage = 'annotated'">
              <option :value="null">Все объекты</option>
              <option v-for="object in prediction.objects" :key="object.id" :value="object.id">Объект {{ object.id }} — {{ object.species_guess?.russian_name || object.result }}</option>
            </select>
          </label>
          <div class="scene-frame">
            <img :src="stageImage" :alt="activeStage === 'annotated' && focusedObject ? 'Рамка объекта ' + focusedObject.id : stageInfo[activeStage][0] + ': фотография анализа'" class="scene-image" />
            <svg v-if="activeStage === 'annotated' && focusedObject" class="focused-frame" :viewBox="'0 0 ' + prediction.image_size.join(' ')" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
              <rect :x="focusedObject.bbox[0]" :y="focusedObject.bbox[1]" :width="focusedObject.bbox[2] - 1" :height="focusedObject.bbox[3] - 1" fill="none" stroke="#ffd740" stroke-width="3" vector-effect="non-scaling-stroke" />
            </svg>
          </div>
          <p v-if="stages.length > 1" class="stage-caption">{{ stageInfo[activeStage][1] }}</p>
          <p v-else-if="prediction.mode === 'objects'" class="stage-caption">В истории сохранены рамки и результаты объектов. Карта границ доступна сразу после анализа.</p>
        </div>
        <details v-if="prediction.mode === 'objects'" class="method-note">
          <summary>Как получен результат</summary>
          <p>Grounding DINO получает фотографию с сохранением пропорций. Для групп и слабых результатов проверяются четыре перекрывающихся участка с запросом «a single mushroom». Слабая находка на целом фото принимается только при совпадении с другим проходом; для новых находок на увеличенных участках порог строже. Затем CLIP проверяет содержимое, удаляются общие рамки над несколькими находками, а выбранная MobileNetV2 или DenseNet121 оценивает съедобность фрагментов.</p>
          <p>CLIP помогает отсеять посторонние объекты. DINOv2 выбирает основную гипотезу по общим признакам. GrabCut отделяет предполагаемый объект от фона, а сглаживание и Кэнни проверяют его границы. Маска используется для уточнения альтернатив, только если она достаточно цельная и устойчивая. При отказе маски сравнение выполняется по общим признакам. Та же проверка применяется к эталонам.</p>
        </details>
      </div>
      <div class="object-results">
        <h2>{{ prediction.mode === 'objects' ? 'Классификация объектов' : 'Ответ модели' }}</h2>
        <p v-if="!prediction.objects.length" class="empty-result">Уверенных находок нет. Гриб может быть на снимке, даже если рамка не появилась.</p>
        <article v-for="object in prediction.objects" :key="object.id" class="object-result">
          <div class="object-heading"><img :src="object.preview" :alt="'Фрагмент объекта ' + object.id" /><div>
            <p class="cv-muted">{{ prediction.mode === 'objects' ? 'Объект ' + object.id : 'Целое фото' }} · ближайший вид</p>
            <h3>{{ object.species_guess?.russian_name || 'Вид не определён' }}</h3>
            <p v-if="object.species_guess" class="species-latin">{{ object.species_guess.latin_name }}</p>
            <p class="edibility-label">Оценка съедобности: {{ object.result.toLowerCase() }}</p>
          </div></div>
          <p v-if="object.species_guess" class="species-note">Предположение по сходству с эталонами. Вид может отличаться.</p>
          <details v-if="object.comparison_mask" class="method-note">
            <summary>Маска для сравнения с эталонами</summary>
            <img :src="object.comparison_mask" width="160" height="160" alt="Принятая маска объекта: белые участки имеют больший вес в признаках DINOv2" />
            <p>Белая область получает больший вес при уточнении похожих видов. Маска прошла проверку границ и устойчивости, но может быть неточной.</p>
          </details>
          <p v-else-if="object.mask_applied === false" class="species-note">Надёжно отделить объект от фона не удалось. Маска не используется; сравнение выполняется по общим признакам DINOv2.</p>
          <div v-for="[key, label] in probabilities" :key="key" class="probability-row">
            <div><span>{{ label }}</span><strong>{{ object.probabilities[key].toFixed(2) }}%</strong></div>
            <meter min="0" max="100" :value="object.probabilities[key]" :aria-label="label">{{ object.probabilities[key] }}%</meter>
          </div>
          <div v-if="object.similar?.length" class="similar-photos">
            <h4>Похожие фото из базы</h4>
            <p>Ближайшие эталоны для видов из справочника. Разные ракурсы помогают сравнению; сходство не подтверждает вид.</p>
            <div v-for="entry in object.similar" :key="entry.latin_name" class="similar-entry">
            <button @click="$emit('show-knowledge', entry.latin_name)">
              <img :src="knowledgeThumbnail(entry.image, 330)" alt="" loading="lazy" @error="imageError" />
              <span>{{ entry.russian_name }}<small>{{ entry.latin_name }}</small><small v-if="entry.attribution" class="photo-credit">{{ entry.attribution }}</small></span>
            </button>
            <a v-if="entry.attribution && entry.source" class="photo-source" :href="entry.source" target="_blank" rel="noopener noreferrer">Источник фотографии</a>
            </div>
          </div>
        </article>
        <p class="result-limit">Проценты — выходы модели, а не измеренная точность. Учебный результат не подтверждает безопасность гриба.</p>
      </div>
    </div>
  </section>
  <section v-else class="analysis-empty"><h1>Пока нет результатов</h1><p>Загрузите фотографию, чтобы выполнить анализ.</p><button class="cv-primary" @click="$emit('new-analysis')">Выбрать фото</button></section>
</template>

<style scoped>
.analysis-heading, .evidence-heading { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
.analysis-heading { margin: 8px 0 24px; flex-wrap: wrap; }
h1 { font-size: clamp(24px, 4vw, 30px); font-weight: 650; margin: 0 0 6px; }
h2 { font-size: 18px; font-weight: 600; margin: 0; }
p { margin: 0; line-height: 1.6; }

.analysis-layout { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 24px; align-items: start; }
.evidence-panel, .object-result { background: var(--cv-surface); border: 1px solid var(--cv-border); border-radius: 16px; padding: 20px; }
.evidence-heading { margin-bottom: 16px; }
.object-count { font-size: 30px; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }
.object-count small { font-size: 14px; font-weight: 400; color: var(--cv-muted); }
.stage-tabs { display: flex; flex-wrap: wrap; border-bottom: 1px solid var(--cv-border); margin-bottom: 16px; gap: 4px 12px; }
.stage-tabs button { font-size: 14px; min-height: 40px; padding: 6px 0; border: 0; border-bottom: 2px solid transparent; color: var(--cv-muted); background: transparent; cursor: pointer; }
.stage-tabs button.active { color: var(--cv-text); border-bottom-color: var(--cv-accent); }
.scene-frame { position: relative; }
.scene-image { display: block; width: 100%; max-height: 480px; object-fit: contain; background: var(--cv-ground); border-radius: 8px; }
.focused-frame { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.object-focus { display: block; margin: 0 0 12px; font-size: 13px; color: var(--cv-muted); }
.object-focus select { display: block; width: 100%; max-width: 100%; margin-top: 4px; padding: 8px; border: 1px solid var(--cv-border); border-radius: 6px; background: var(--cv-ground); color: var(--cv-text); }
.stage-caption { font-size: 14px; color: var(--cv-muted); margin-top: 12px; }
.method-note { margin-top: 20px; font-size: 14px; }
summary { cursor: pointer; font-size: 16px; font-weight: 600; }
.method-note p { margin-top: 10px; color: var(--cv-muted); }
.object-results > h2 { margin-bottom: 16px; }
.object-result { margin-bottom: 16px; }
.object-heading { display: flex; align-items: center; gap: 16px; margin-bottom: 16px; }
.object-heading img { width: 88px; height: 88px; object-fit: contain; border: 1px solid var(--cv-border); border-radius: 8px; }
.object-heading p { font-size: 14px; }
.object-heading > div { min-width: 0; }
.object-heading .species-latin { font-style: italic; color: var(--cv-muted); }
.object-heading .edibility-label { margin-top: 6px; font-size: 13px; }
.species-note { font-size: 13px; color: var(--cv-muted); margin: -4px 0 16px; }
h3 { font-size: 20px; font-weight: 600; margin: 4px 0 0; }
.probability-row { margin-top: 10px; }
.probability-row > div { display: flex; justify-content: space-between; gap: 12px; font-size: 14px; }
.probability-row strong { font-weight: 500; font-variant-numeric: tabular-nums; white-space: nowrap; }
meter { width: 100%; height: 10px; display: block; margin-top: 4px; appearance: none; border: 0; background: var(--cv-tint); border-radius: 8px; }
meter::-webkit-meter-bar { background: var(--cv-tint); border: 0; border-radius: 8px; }
meter::-webkit-meter-optimum-value { background: var(--cv-accent); border-radius: 8px; }
meter::-moz-meter-bar { background: var(--cv-accent); }
.result-limit, .empty-result { font-size: 14px; color: var(--cv-muted); line-height: 1.6; }
.similar-photos { margin-top: 20px; border-top: 1px solid var(--cv-border); padding-top: 16px; }
.similar-photos h4 { font-weight: 600; margin: 0; }
.similar-photos > p { font-size: 13px; color: var(--cv-muted); margin: 4px 0 12px; }
.similar-photos button { display: flex; align-items: center; gap: 12px; width: 100%; text-align: left; padding: 8px; margin-top: 4px; border-radius: 8px; border: 1px solid var(--cv-border); color: var(--cv-text); background: var(--cv-ground); cursor: pointer; }
.similar-photos button:hover { border-color: var(--cv-accent); }
.similar-photos img { width: 56px; height: 56px; object-fit: cover; border-radius: 4px; }
.similar-photos small { display: block; color: var(--cv-muted); font-size: 12px; }
.similar-photos .photo-credit { margin-top: 4px; font-size: 10px; }
.photo-source { display: block; font-size: 11px; color: var(--cv-muted); text-align: right; margin: 3px 0 8px; text-decoration: underline; }
.analysis-empty { padding: 40px 0; }
.analysis-empty p { margin-bottom: 20px; }
@media (max-width: 800px) { .analysis-layout { grid-template-columns: 1fr; } .scene-image { max-height: 380px; } }
@media (max-width: 420px) { .evidence-panel, .object-result { padding: 16px; } .object-heading img { width: 72px; height: 72px; } h3 { font-size: 18px; } }
</style>
