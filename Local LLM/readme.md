# 🤖 Локальный чат-бот на базе Qwen 2.5 (Ollama)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama)
![Model](https://img.shields.io/badge/Model-Qwen2.5--7B-green)
![API](https://img.shields.io/badge/API-OpenAI%20Compatible-lightgrey)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

Простой и эффективный локальный чат-бот на Python, использующий модель **Qwen 2.5 (7B)** через локальный сервер **Ollama**. Скрипт демонстрирует управление историей диалога, настройку системного промпта и строгое следование языковым правилам.

---

## 📌 Описание

Данный проект представляет собой класс `ChatBot`, который обертывает вызовы к API Ollama, совместимому с форматом OpenAI. Бот настроен на строгое соблюдение русского языка, сохранение контекста беседы и выполнение жестких инструкций, заданных в `system_prompt`.

---

## ⚙️ Требования

Перед запуском убедитесь, что у вас установлены следующие компоненты:

1. **Python 3.9 или выше**
2. **Ollama** ([официальный сайт](https://ollama.com/)) — должен быть установлен и запущен в фоновом режиме.
3. **Модель Qwen 2.5** — скачайте её через терминал: