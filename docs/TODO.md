# Kora OS — Бэклог задач

- [x] **«Умный» док без дубликатов окон (`wlrctl` / `kora-launch`)**:
  - Добавлен `wlrctl` в `OPTIONAL` (`build/kora-build.sh`), обёртка `kora-launch` и вызов через `kora-launch` в `waybar/dock.json`.
- [x] **История буфера обмена (`cliphist`)**:
  - Добавлен `cliphist` в `OPTIONAL`, автозапуск `wl-paste --watch cliphist store` в `labwc/autostart`, `kora-clipboard` и хоткей `Win+Shift+V`.
- [x] **Профиль железа и компактный агент в `kora-settings`**:
  - В `kora-settings` выводится реальная скорость (`tok/s`) и бюджет RAM из `~/.config/kora/hw_profile.json`.
- [x] **Опциональные macOS-анимации и blur (`wayfire`)**:
  - Добавлен `wayfire` в `OPTIONAL`, конфиг `etc/skel/.config/wayfire.ini` (zoom/blur/traffic lights) и сессия `kora-wayfire.desktop`.
- [x] **Журнал действий агента + «Откатить» (Undo)**:
  - `kora-agentd` пишет `~/.local/share/kora/agent_undo.jsonl` и поддерживает откат (`откати` / `undo` / `undo_last`).
- [x] **Сквозной голосовой цикл (`Win+Alt+V` → `kora-agentd`)**:
  - `kora-voice --toggle --agent` передаёт распознанный текст напрямую в `kora-intent-bar --query`.
- [ ] **Единый MCP-слой инструментов ОС**:
  - Унифицировать системные инструменты между `kora-agentd` и `kora-code-mcp`.
- [ ] **Сборка ISO `v0.6.0` и тест в QEMU**:
  - Дождаться завершения GitHub Actions по тегу `v0.6.0` и записать на флешку.
