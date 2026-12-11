# Kora OS — Бэклог задач (после блока 1)

- [ ] **«Умный» док без дубликатов окон (`wlrctl` / `wlr/taskbar`)**:
  - Добавить `wlrctl` в `build/kora-build.sh` и обёртку фокусировки/разворота уже открытого окна по клику на иконку в `waybar/dock.json` + индикаторная точка под активными приложениями.
- [ ] **История буфера обмена (`cliphist`)**:
  - Установить `cliphist` в `build/kora-build.sh`, запускать `wl-paste --watch cliphist store` в `labwc/autostart` и повесить меню истории (`cliphist list | wofi --dmenu | cliphist decode | wl-copy`) на `Win+Shift+V`.
- [ ] **Выбор компактного ИИ-агента в `kora-settings`**:
  - Добавить кнопку «Поставить компактного агента» (`Qwen3.5-0.8B` ~400 МБ для 2–4 ГБ RAM / `Qwen3.5-2B` ~1 ГБ для 4–8 ГБ RAM) через загрузку/конвертацию `.kora4` с выводом реальной скорости (`tok/s`) и бюджета памяти из `~/.config/kora/hw_profile.json`.
- [ ] **Опциональные macOS-анимации и blur (`wayfire`)**:
  - Добавить профиль/сессию на `wayfire` (анимация zoom/fade/magic lamp при открытии и сворачивании окон, glass blur верхнего бара и дока) с сохранением `labwc` по умолчанию для слабых ПК.
- [ ] **Сборка ISO `v0.6.0` и тест в QEMU**:
  - Собрать `kora-os-0.6.0-amd64.iso` через `build/kora-build.sh` (с `kora-cheetah v2.4.0` и macOS-оформлением) и прогнать `build/tools/boot-test.sh`.
