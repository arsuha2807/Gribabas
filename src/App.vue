<script setup>
import {
  ref,
  onMounted,
  provide,
  watch
} from 'vue'

import Dashboard from './components/Dashboard.vue'
import History from './components/History.vue'
import DragDropImage from './components/DragDropImage.vue'
import KnowledgeBase from './components/KnowledgeBase.vue'

const currentPage = ref('home')
const knowledgeSearch = ref('')
const showKnowledge = (name = '') => {
  knowledgeSearch.value = name
  currentPage.value = 'knowledge'
}

watch(currentPage, () => window.scrollTo({ top: 0, behavior: 'instant' }))

const darkMode = ref(false)

const history = ref([])

const language = ref('ru')

const lastPrediction = ref(null)

const selectedModel = ref(
  localStorage.getItem('selectedModel')
  || 'mobilenet'
)

provide(
  'selectedModel',
  selectedModel
)

provide(
  'history',
  history
)

const translations = {

  ru: {

    title: 'Грибабас',

    dashboard: 'Дашборд',

    history: 'История',

    knowledge: 'База знаний',

    mobile: 'MobileNetV2',

    dense: 'DenseNet121'
  },

  en: {

    title: 'Gribabas',

    dashboard: 'Dashboard',

    history: 'History',

    knowledge: 'Knowledge Base',

    mobile: 'MobileNetV2',

    dense: 'DenseNet121'
  }
}

const onPrediction = (data) => {

  lastPrediction.value = data

  currentPage.value = 'dashboard'
}

const toggleTheme = () => {

  document.documentElement.classList.add(
    'theme-anim'
  )

  setTimeout(() => {

    darkMode.value = !darkMode.value

    if (darkMode.value) {

      document.documentElement.classList.add(
        'dark'
      )

      localStorage.setItem(
        'theme',
        'dark'
      )

    } else {

      document.documentElement.classList.remove(
        'dark'
      )

      localStorage.setItem(
        'theme',
        'light'
      )
    }

    setTimeout(() => {

      document.documentElement.classList.remove(
        'theme-anim'
      )

    }, 700)

  }, 120)
}

const switchModel = () => {

  if (
    selectedModel.value ===
    'mobilenet'
  ) {

    selectedModel.value =
      'densenet'

  } else {

    selectedModel.value =
      'mobilenet'
  }

  localStorage.setItem(
    'selectedModel',
    selectedModel.value
  )
}

onMounted(() => {

  const savedTheme =
    localStorage.getItem('theme')

  if (savedTheme === 'dark') {

    darkMode.value = true

    document.documentElement.classList.add(
      'dark'
    )
  }

  const savedLanguage =
    localStorage.getItem('language')

  if (savedLanguage) {

    language.value = savedLanguage
  }
})
</script>

<template>

<div class="min-h-screen relative overflow-hidden">

  <div class="theme-fade"></div>

  <div class="mushroom-bg"></div>

  <header class="glass-header">

    <div class="max-w-7xl mx-auto px-10 md:px-14 lg:px-16 py-5 flex items-center justify-between flex-wrap gap-8">

      <button
        @click="currentPage = 'home'"
        class="logo-button"
      >

        <img
          src="/favicon.svg"
          class="logo-image"
          draggable="false"
        />

        <div class="text-left">

          <span class="logo-title">

            {{ translations[language].title }}

          </span>

        </div>

      </button>

      <div class="flex items-center gap-5 md:gap-6 flex-wrap">

        <div
          class="model-switch"
          @click="switchModel"
          role="button"
          tabindex="0"
          :aria-label="'Выбрана модель ' + selectedModel + '. Переключить модель'"
          @keydown.enter="switchModel"
          @keydown.space.prevent="switchModel"
        >

          <div
            class="model-slider"

            :class="{
              active:
              selectedModel ===
              'densenet'
            }"
          ></div>

          <div
            class="model-option"

            :class="{
              selected:
              selectedModel ===
              'mobilenet'
            }"
          >

            {{ translations[language].mobile }}

          </div>

          <div
            class="model-option"

            :class="{
              selected:
              selectedModel ===
              'densenet'
            }"
          >

            {{ translations[language].dense }}

          </div>

        </div>

        <button
          @click="currentPage='dashboard'"
          class="mushroom-btn"
        >
          {{ translations[language].dashboard }}
        </button>

        <button
          @click="currentPage='history'"
          class="mushroom-btn"
        >
          {{ translations[language].history }}
        </button>

        <button
          @click="showKnowledge()"
          class="mushroom-btn"
        >
          {{ translations[language].knowledge }}
        </button>

        <select
          v-model="language"
          class="lang-select"

          @change="
            localStorage.setItem(
              'language',
              language
            )
          "
        >

          <option value="ru">
            🇷🇺 Русский
          </option>

          <option value="en">
            🇺🇸 English
          </option>

        </select>

        <button
          @click="toggleTheme"
          class="theme-btn"
        >
          {{ darkMode ? '☀️' : '🌙' }}
        </button>

      </div>

    </div>

  </header>

  <main class="max-w-7xl mx-auto p-6">

    <transition
      name="fade"
      mode="out-in"
    >

      <DragDropImage

        v-if="currentPage === 'home'"

        key="home"

        @prediction="onPrediction"
      />

      <Dashboard

        v-else-if="
          currentPage === 'dashboard'
        "

        key="dashboard"

        :prediction="lastPrediction"
        @new-analysis="currentPage = 'home'"
        @show-knowledge="showKnowledge"
      />

      <KnowledgeBase

        v-else-if="
          currentPage === 'knowledge'
        "

        key="knowledge"
        :initial-search="knowledgeSearch"
      />

      <History

        v-else

        key="history"
        @new-analysis="currentPage = 'home'"
        @show-knowledge="showKnowledge"
      />

    </transition>

  </main>

</div>

</template>

<style scoped>

.fade-enter-active,
.fade-leave-active {

  transition:
    opacity .25s ease;
}

.fade-enter-from,
.fade-leave-to {

  opacity: 0;
}

.model-switch {

  position: relative;

  width: 240px;
  height: 42px;

  border-radius: 999px;

  background:
    rgba(255,255,255,.08);

  backdrop-filter:
    blur(24px);

  border:
    1px solid rgba(255,255,255,.08);

  display: flex;

  align-items: center;

  cursor: pointer;

  overflow: hidden;

  padding: 6px;
}

.model-slider {

  position: absolute;

  width: calc(50% - 6px);
  height: calc(100% - 12px);

  border-radius: 999px;

  background:
    linear-gradient(
      180deg,
      #ff6b7d,
      #d62839
    );

  left: 6px;

  transition:
    all .45s cubic-bezier(.22,1,.36,1);

  box-shadow:
    0 10px 30px rgba(255,0,70,.3);
}

.model-slider.active {

  left: calc(50%);
}

.model-option {

  position: relative;

  z-index: 2;

  width: 50%;

  display: flex;

  align-items: center;

  justify-content: center;

  gap: 8px;

  font-size: 13px;

  font-weight: 900;

  color:
    var(--cv-muted);

  transition:
    .35s ease;
}

.model-option.selected {

  color: white;

  transform:
    scale(1.03);
}

</style>
