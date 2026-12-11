<p align="center"><img src="build/brand/logo.svg" width="120" alt="Kora OS"></p>

<h1 align="center">Kora OS (v0.6.0)</h1>

<p align="center">
Лёгкая операционная система на Linux (Ubuntu 24.04) со стилем macOS и встроенным офлайн ИИ-агентом для слабых ПК (от 2–4 ГБ RAM).<br>
A lightweight macOS-inspired Linux OS (Ubuntu 24.04) with a built-in offline AI agent designed for low-end PCs (2–4 GB RAM+).
</p>

<p align="center">
<a href="../../releases/latest"><b>⬇ Скачать ISO / Download</b></a> ·
<a href="#-русский">Русский</a> ·
<a href="#-english">English</a>
</p>

<p align="center"><img src="docs/desktop.png" width="720" alt="Kora OS desktop"></p>

---

## 🇷🇺 Русский

### Чем Kora OS отличается
- **Оформление как в macOS при лёгкости Linux:** Wayland-стек `labwc + waybar` (и опциональная сессия `Wayfire` с анимацией открытия окон и blur). Окна открываются по центру со светофором слева (`#ff5f57` / `#febc2e` / `#28c840`), верхний бар, стеклянный док без дубликатов (`kora-launch`), `Alt+Tab` и **Control Center** по клику на часы/шестерёнку.
- **8 встроенных тем:** тёмные (`night`, `ocean`, `forest`, `sunset`, `graphite`) и светлые (`day`, `dawn`, `mist`) через `kora-theme` и `kora-settings`.
- **Локальный ИИ без тормозов (`kora-cheetah v2.4.0`):** собственный C11-движок (~150 КБ) с авто-бенчмарком железа, `O_DIRECT` (не забивает Page Cache), `IOPRIO_CLASS_IDLE`, `SCHED_IDLE`, контролем `PSI` и Hot-Expert LRU-кэшем.
- **Умный Spotlight (`Win+Space`), голос (`Win+Alt+V`) и Undo:** свободные команды идут в локальную модель со строгим JSON-роутингом, опасные команды требуют подтверждения, а изменения можно откатить (`откати` / `undo`).
- **Встроенная IDE `Kora Code` (`:8088`):** локальный ИИ-редактор кода прямо в браузере или нативном окне GTK4.
- **Приватность и «Модуль РФ»:** кнопка приватности отключает микрофон и облако; стек Госуслуги / Рутокен / КриптоПро вынесен в отключаемый `kora-ru-module` (`0 МБ` RAM в фоне).

### Горячие клавиши
| Клавиши | Действие |
| :--- | :--- |
| `Win + Space` | Умный Spotlight (`kora-intent-bar`) |
| `Win + V` / `Win + Alt + V` | Голосовой ввод / Голос → ИИ-агент |
| `Win + Shift + V` | История буфера обмена (`cliphist`) |
| `Alt + Tab` / `Win + Tab` | Переключение окон |
| `Win + Return` | Терминал (`foot`) |
| `Win + I` / `Win + Q` / `Win + L` | Настройки / Закрыть окно / Блокировка |

### Сборка ISO
```bash
sudo ./build/kora-build.sh kora-os-0.6.0-amd64.iso
```

---

## 🇬🇧 English

**Kora OS v0.6.0** is an Ubuntu 24.04-based Wayland desktop (`labwc` / optional `Wayfire` + `waybar`) styled after macOS, built to run smoothly on 2–4 GB RAM laptops with an embedded offline AI engine (**`kora-cheetah v2.4.0`**).

- **macOS-like UX:** centered windows with left traffic lights, 8 dark/light themes, smart dock (`kora-launch`), `Alt+Tab`, clipboard history (`Win+Shift+V`), and a `Control Center` menu.
- **Zero-side-effect Local AI:** `kora-cheetah` auto-probes RAM/CPU/SSD (`bench`), uses `O_DIRECT` + `SCHED_IDLE` + `PSI` guard so local LLMs never freeze the desktop, powers `Win+Space` JSON tool-routing with confirmation & Undo, and serves **Kora Code IDE**.
