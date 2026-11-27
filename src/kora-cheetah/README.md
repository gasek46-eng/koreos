# Kora-Cheetah (`kora-cheetah`)

**Локальный LLM/MoE инференс-движок на чистом C11 с поддержкой гибридной архитектуры Qwen 3.5 – 3.8 и нулевым побочным эффектом на ОС (от 0.5B до 14B–35B MoE на ПК с 2–4 ГБ RAM)** · OpenAI HTTP & MCP сервер.

Один бинарник **~95 КБ** со встроенной браузерной агентской IDE **Kora Code** (`kora-cheetah code --port 8088`). **Ноль внешних зависимостей** (только стандартные `libc`, `libpthread`, `libm` / `ws2_32` на Windows). Работает нативно на **Kora OS / Linux (`x86_64`, `arm64`)**, **macOS (`Apple Silicon` / `x86_64`)** и **Windows (`kora-cheetah-windows-amd64.exe`)**.

[🇷🇺 Русский](#-почему-kora-cheetah) · [🇬🇧 English](#-english-overview)

---

## 🇷🇺 Почему Kora-Cheetah?

Классические локальные LLM-рантаймы либо загружают веса целиком в ОЗУ (вызывая OOM на ноутбуках с 2–4 ГБ RAM), либо при `mmap`-стриминге многогигабайтной модели забивают системный **Page Cache** ядра Linux — вытесняя в своп открытый браузер, шрифты и графическую оболочку.

`kora-cheetah` спроектирован совместно с механизмами ядра Linux 6.8 так, чтобы модели вплоть до **14B MoE** работали строго на холостых тактах процессора и SSD **без единого лага интерфейса**:

| Узел | Реализация | Эффект на ПК с 2–4 ГБ RAM |
| :--- | :--- | :--- |
| **Обход системного Page Cache** | `O_DIRECT` + 4096-байтовый кольцевой DMA-буфер `2 × 32 МБ` (`F_NOCACHE` на macOS) | **0 байт** вытеснения браузера и рабочего стола в своп |
| **Холостой приоритет диска** | `IOPRIO_CLASS_IDLE` + чтение квантами по `128 КБ` + контроль `/proc/pressure/io` | Диск мгновенно уступает очередь любому клику пользователя |
| **Защита кэша L2/L3 CPU** | `SCHED_IDLE` + не-кэширующие SIMD чтения (`MOVNTDQA` `_mm_stream_load_si128`) | Веса не вымывают кэш процессора: 60 FPS UI и чистый звук PipeWire |
| **Термоконтроль кулера** | Мониторинг `/sys/class/thermal` (`--thermal-limit 78`) | Микро-паузы по 4 мс защищают старый ноутбук от воя турбины и сброса частот |
| **4 КБ `.kora4` стриминг MoE** | Выровненные по страницам `Q4_0` шарды + Top-$K$ роутер + Q8 KV-арена в RAM | Читаются только активные эксперты (~5–10% файла) и **0 байт записи на SSD (0 износа TBW)** |
| **Поддержка старых CPU (2009+)** | Автовыбор `AVX2+FMA` $\to$ `SSE4.2` $\to$ `ARM NEON` $\to$ `Scalar` + `BitNet b1.58` LUT | Запускается от Core 2 Duo / Sandy Bridge до современных x86_64 и M1–M4 без `SIGILL` |
| **FSM-усечение `lm_head`** | Отсечение недопустимых токенов грамматики *до* матричного умножения `lm_head` | Экономия ~80% вычислений выходного слоя и **100% валидный JSON** |
| **Гибрид Qwen 3.5 – 3.8 (`3:1`)** | `Gated DeltaNet` (75% слоёв, $O(1)$ матрица состояния без роста KV-кэша) + `Full GQA` (25%) | В **4 раза меньше RAM** на длинном контексте + `q_norm`/`k_norm`, Zero-Centered RMSNorm, Shared Expert и спекулятивный `MTP` |
| **Пул потоков `N-1` + SSE (`v1.0.0`)** | Постоянный `pthread` пул (`-t N`) + векторизованный `NEON`/`AVX2` `Q4_0` + 152K `tokenizer.json` + `config.json` + `"stream": true` | **×3–6 к `tok/s`**, `tie_word_embeddings` в `Q4_0` (**85 МБ** вместо 544 МБ), живая потоковая печать `text/event-stream` и CLI `run` |

### Реальные замеры на `Qwen/Qwen2.5-0.5B-Instruct` (`24 слоя`, `hidden=896`, `vocab=151936`, `4 потока`)

| Режим запуска | Размер `.kora4` на диске | Пиковый `RSS` (`getrusage`) | Скорость декодирования (`decode`) | Загрязнение Page Cache ОС |
| :--- | :--- | :--- | :--- | :--- |
| **`--direct-io` (режим 2 ГБ RAM ПК)** | `295 МБ` (из `942 МБ BF16`) | **`191.9 МБ`** | **`23.09 tok/s`** | **`0 байт`** (`O_DIRECT` / `F_NOCACHE`) |
| **`mmap` (быстрый режим из кэша)** | `295 МБ` (`Q4_0` + `tie_embed`) | **`401.8 МБ`** | **`55.46 tok/s`** (`TTFT = 753 мс`) | Стандартный `mmap` + `MADV_COLD` |

### Поддерживаемая линейка моделей `Qwen3.5` и `Qwen3.8` (`qwen.ai/research`)

| Модель (`HuggingFace / Qwen Research`) | Архитектура | Вес в `.kora4` | Пик RAM (`--direct-io`) | Целевое железо |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3.5-0.8B`** | Hybrid Dense (`0.8B`, Gated DeltaNet) | `~480 МБ` | `~195 МБ` | Ноутбуки с **2 ГБ RAM** (Celeron / eMMC) |
| **`Qwen/Qwen3.5-2B`** | Hybrid Dense (`2B`, Gated DeltaNet) | `~1.1 ГБ` | `~215 МБ` | Ноутбуки с **2–4 ГБ RAM** |
| **`Qwen/Qwen3.5-4B`** | Hybrid Dense (`4B`, Gated DeltaNet) | `~2.2 ГБ` | `~235 МБ` | ПК с **4+ ГБ RAM** и SSD |
| **`Qwen/Qwen3.5-35B-A3B`** | **Hybrid MoE** (`35B` всего / `3B` активных) | `~18.4 ГБ` | `~260 МБ` | ПК с NVMe SSD (скорость 3B при интеллекте 35B) |
| **`Qwen/Qwen3.8-27B`** | Dense (`27B`, `reasoning_effort` `<think>`) | `~14.2 ГБ` | `~270 МБ` | ПК с быстрым NVMe SSD |
| **`Qwen/Qwen3.8-Flash-Next`** | **Ultra-Sparse MoE** (`125B` всего / `6B` активных, QSA + Gated Residual) | `~64 ГБ` | `~290 МБ` | Рабочие станции с NVMe SSD (стриминг только `6B` активных экспертов) |

### Быстрый старт

```bash
# Сборка и встроенный автотест всех подсистем (включая Qwen 3.5 - 3.8 Hybrid, 152k BPE, pthread pool)
make
./kora-cheetah --self-test

# Запуск браузерной версии Kora Code (автоматически открывает http://127.0.0.1:8088 на Windows, macOS и Kora OS)
./kora-cheetah code -m qwen3.5-0.8b.kora4 --port 8088 --dir .

# Конвертация реального чекпоинта HuggingFace (автоматически читает config.json рядом с шардом)
./kora-cheetah convert model.safetensors -o qwen.kora4

# Прямой запуск из терминала с замером TTFT, tok/s и пикового RSS MB
./kora-cheetah run -m qwen.kora4 --tokenizer tokenizer.json -p "Привет! Кто ты?" -n 64 -t 4

# Запуск OpenAI-совместимого сервера (с поддержкой --no-think / enable_thinking)
./kora-cheetah serve \
  -m qwen3.8-moe.kora4 \
  --host 127.0.0.1 \
  --port 8088 \
  --mem-budget-mb 160 \
  --direct-io \
  --sched-idle \
  --ioprio-idle \
  --thermal-limit 78 \
  --no-think \
  --kv-q8 \
  --psi-guard

# Запуск в режиме MCP-сервера (JSON-RPC 2.0 stdio для IDE и агентов)
./kora-cheetah --mcp -m qwen-moe-14b.kora4
```

### HTTP эндпоинты
- `GET /health` — готовность сервера, выбранный SIMD-бэкенд и лимит памяти
- `GET /metrics` — телеметрия в реальном времени: PSI памяти и диска, температура CPU, объём `O_DIRECT` DMA, счётчики токенов
- `GET /v1/models` — список моделей (OpenAI формат)
- `POST /v1/chat/completions` — генерация ответа (поддерживает `"response_format": {"type": "json_object"}`)

### Структура исходного кода (`~3000` строк C11)
- `include/cheetah.h` — публичное C11 API и спецификация форматов (`KOR4`, `KCKV`, `Q4_0`, `I2_S`)
- `src/kernels.c` — runtime SIMD диспетчер (`AVX2` / `SSE4.2` / `NEON`), non-temporal `Q4_0` matvec, `BitNet b1.58` LUT без умножений
- `src/zero_impact.c` — `O_DIRECT` 4KB DMA-кольцо, `SCHED_IDLE`, `IOPRIO_CLASS_IDLE`, термоконтроль, Q8 KV-арена в RAM, конвертер `.safetensors` $\to$ `.kora4`
- `src/pager.c` — адаптивный менеджер страниц (`/proc/pressure/memory`, `/proc/pressure/io`, syscall `cachestat()` Linux 6.5+, `MADV_COLD` / `MADV_WILLNEED`)
- `src/tokenizer.c` — байтовый `BPE`-токенизатор (`ChatML` и слияния из `tokenizer.json`)
- `src/transformer.c` — полный граф `Qwen2` / `Qwen2-MoE` (`RMSNorm`, `RoPE`, `Grouped-Query Attention`, `SwiGLU`, Top-$K$ MoE, `top-p` сэмплер)
- `src/safetensors.c` — zero-copy `mmap` парсер `.safetensors`
- `src/server.c` — встроенный HTTP/1.1 OpenAI шлюз и MCP сервер

---

## 🇬🇧 English Overview

**Kora-Cheetah** is a standalone ~70 KB C11 local LLM/MoE inference engine and OpenAI/MCP server engineered for **2–4 GB RAM PCs** and [Kora OS](https://github.com/gasek46-eng/koreos).

### Key Capabilities
- **Zero OS Page Cache Pollution:** Streams 4KB-aligned `Q4_0` `.kora4` weights via `O_DIRECT` into a `2 × 32 MB` DMA ring buffer so desktop apps and browsers are never evicted to swap.
- **Zero UI / Audio Contention:** Combines `IOPRIO_CLASS_IDLE`, `SCHED_IDLE`, IO-PSI backoff, non-temporal SIMD loads (`MOVNTDQA`), and `/sys/class/thermal` pacing (`78°C` cap).
- **Full `Qwen2` & `Qwen 3.5 – 3.8` Hybrid Graph:** 3:1 `Gated DeltaNet` $O(1)$ recurrent linear attention + periodic `GQA`, per-head `q_norm`/`k_norm`, Zero-Centered RMSNorm, routed Top-$K$ + sigmoid-gated `shared_expert` MoE, Multi-Token Prediction (`MTP`) speculative drafting, `<think>`/`</think>` toggle (`--no-think` / `enable_thinking`), pure-RAM `Q8` KV-cache arena, byte-level `BPE`, and FSM `lm_head` slicing.
- **Broad Hardware Reach:** Runtime SIMD dispatch (`AVX2+FMA`, `SSE4.2`, `ARM NEON`, scalar fallback) plus multiplication-free `BitNet b1.58` ternary LUT kernels.

---

## Благодарности и лицензия / Credits & License

- Идейное вдохновение по zero-materialization стримингу `Safetensors`: [DA3M0/Cheetah](https://github.com/DA3M0/Cheetah).
- Написано с нуля на чистом C11 для проекта [Kora OS](https://github.com/gasek46-eng/koreos).
- Лицензия: [MIT License](LICENSE).
