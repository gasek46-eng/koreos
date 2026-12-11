# Kora-Cheetah (`kora-cheetah` v2.4.0)

**Ультралёгкий локальный LLM/MoE инференс-движок на C11 + Metal GPU** с нулевым побочным эффектом на ОС и встроенной агентской IDE **Kora Code** (`--port 8088`).

- **Один бинарник (~150 КБ)** без внешних runtime-зависимостей (`libc`, `pthread`, `libm`; на macOS — `Metal.framework`).
- **Кроссплатформенность**: **macOS (Apple Silicon / Intel)**, **Linux (`x86_64`, `arm64`)**, **Windows (`amd64`)**.
- **Авто-профилирование железа (`cheetah_hw_probe`)**: при запуске автоматически определяет ОС, архитектуру, SIMD (`NEON+SDOT`, `AVX2`, `SSE4.2`), GPU/Metal, свободную RAM и выставляет `--mem-budget-mb` (~70% доступной памяти), число потоков, `--direct-io` и рекомендуемое квантование.

---

## Ключевые технологии ускорения

| Компонент | Реализация | Эффект |
| :--- | :--- | :--- |
| **Metal 1-CB Zero-Copy Decode** | Весь прогон всех слоёв + `lm_head` + GPU `argmax` в **1 CommandBuffer** (`MTLResourceStorageModeShared`) | **0 синхронизаций CPU↔GPU** на токен, до **~60.6 tok/s** на M1 |
| **`Q4_0_F16` 4-row + `half` DeltaNet** | Векторизованные 4-строчные ядра (`ushort` / `float4`) + state-матрица `S` DeltaNet в `fp16` | **2×** меньше трафика памяти и ~3.5× ускорение Metal GPU |
| **Квантование и прунинг словаря** | `repack` (`Q4_0_F16`), `compress` (smart/imatrix), `tools/prune_vocab.py` (248K → ~45K RU/EN/Code) | Экономия до **45%** памяти и +15–20% к скорости `lm_head` |
| **Kora4 4 КБ стриминг + `O_DIRECT`** | Выровненный формат `.kora4` + `F_NOCACHE`/`O_DIRECT` + Q8 KV-арена + `SCHED_IDLE` | Запуск моделей от `0.8B` до `35B MoE` без вытеснения ОС в своп |
| **Гибрид Qwen 3.5 – 3.8 (`3:1`)** | `Gated DeltaNet` (75% слоёв, $O(1)$ состояние) + `Full GQA` (25%) + `MTP` + `qk_norm` | В **4×** меньше RAM на длинном контексте |
| **Kora Code (`:8088`)** | Встроенный OpenAI-совместимый HTTP-сервер + браузерная IDE с файловым деревом и диффами | Локальный ИИ-ассистент разработчика в одном окне браузера |

---

## Реальные замеры (Apple M1 8 GB, Metal GPU 1-CB)

| Модель | Формат | Скорость декодирования |
| :--- | :--- | :--- |
| **`Qwen3.5-0.8B`** | `Q4_0_F16` (`407.5 MB`) | **`59.6 – 60.6 tok/s`** |
| **`Qwen2.5-Coder-1.5B`** | `Q4_0_F16` (`921.0 MB`) | **`38.5 tok/s`** |
| **`Qwen3.5-4B-ru`** | `Q4_0_F16` (`~2.4 GB`) | **`15.15 tok/s`** |

---

## Быстрый старт

```bash
# 1. Сборка и автотест всех подсистем
make
./kora-cheetah --self-test

# 2. Авто-бенчмарк железа и пропускной способности (пишет models/.hw_profile.json)
./kora-cheetah bench -m models/qwen3.5-0.8b.kora4 --tokenizer models/qwen3.5-0.8b.tokenizer.json

# 3. Запуск Kora Code IDE (http://127.0.0.1:8088) с авто-бюджетом памяти
./kora-cheetah code -m models/qwen2.5-coder-1.5b.kora4 --port 8088 --dir .

# 4. Запуск из CLI
./kora-cheetah run -m models/qwen3.5-0.8b.kora4 -p "Write a C hello world" --no-think

# 5. Конвертация, репак в Q4_0_F16 и smart-сжатие
./kora-cheetah convert model.safetensors -o model.kora4 --config config.json
./kora-cheetah repack model.kora4 model-f16.kora4
./kora-cheetah compress model.kora4 -o model-smart.kora4 --imatrix tokenizer.json
```

---

## HTTP API (`kora-cheetah code`)
- `POST /v1/chat/completions` — OpenAI-совместимый SSE-стриминг
- `GET /api/system` — железо, ОС, SIMD, GPU/Metal, `auto_budget_mb`, `rec_quant`, температура и PSI
- `GET /api/models` — доступные модели `.kora4`
