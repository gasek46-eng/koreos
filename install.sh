#!/bin/bash
# Kora shell on top of an existing Ubuntu 24.04 / 26.04 LTS — no USB stick needed.
#   curl -fsSL https://raw.githubusercontent.com/gasek46-eng/koreos/main/install.sh | bash
# Adds a "Kora" session to the login screen; your current desktop stays available.
set -euo pipefail
REPO=${KORA_REPO:-https://github.com/gasek46-eng/koreos}
BRANCH=${KORA_BRANCH:-main}
say() { echo -e "\033[1;35mKora:\033[0m $*"; }

[ "$(id -u)" = 0 ] && { echo "Запускайте от обычного пользователя (sudo спросит пароль сам)."; exit 1; }
. /etc/os-release
case "${VERSION_ID:-}" in 24.04|26.04) ;; *) say "проверено на Ubuntu 24.04 / 26.04, у вас ${PRETTY_NAME:-unknown} — продолжаю на ваш риск"; sleep 3;; esac

PKGS=(
  xdg-desktop-portal-gtk labwc xwayland
  waybar wofi swaybg swaylock swayidle mako-notifier foot wlsunset grim slurp wl-clipboard libnotify-bin wdisplays
  pipewire pipewire-pulse wireplumber blueman brightnessctl power-profiles-daemon upower
  pcscd libccid libpcsclite1 libnss3-tools zram-tools
  fonts-inter fonts-noto-color-emoji fonts-materialdesignicons-webfont papirus-icon-theme breeze-cursor-theme gnome-themes-extra
  libglib2.0-bin python3-gi gir1.2-gtk-4.0 gir1.2-adw-1
  nautilus gnome-calculator gnome-text-editor file-roller mpv epiphany-browser extrepo git
)
OPTIONAL_PKGS=(hyprland hyprlock hypridle xdg-desktop-portal-hyprland adw-gtk3)

say "устанавливаю пакеты (нужен пароль администратора)"
sudo apt-get update
sudo apt-get install -y --no-install-recommends "${PKGS[@]}"
AVAIL_OPT=()
for p in "${OPTIONAL_PKGS[@]}"; do
  if apt-cache show "$p" >/dev/null 2>&1; then
    AVAIL_OPT+=("$p")
  fi
done
if [ "${#AVAIL_OPT[@]}" -gt 0 ]; then
  sudo apt-get install -y --no-install-recommends "${AVAIL_OPT[@]}" || true
fi

say "скачиваю Kora"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
git clone -q --depth 1 -b "$BRANCH" "$REPO" "$T/k"
O=$T/k/build/overlay

say "копирую файлы системы"
sudo cp -a "$O/usr/local/bin/." /usr/local/bin/
sudo rm -rf /usr/local/bin/__pycache__
sudo find /usr/local/bin -maxdepth 1 -type f \( -name 'kora-*' -o -name 'brightnessctl' \) -exec chmod 0755 {} +
sudo find /usr/local/bin -maxdepth 1 -type f \( -name 'kora-*' -o -name 'brightnessctl' \) -exec chown root:root {} +
sudo rm -f /usr/local/bin/kora-postinstall /usr/local/bin/kora-install

sudo mkdir -p /usr/share/kora/ru-module /usr/share/wayland-sessions
sudo cp -a "$O/usr/share/kora/." /usr/share/kora/
if [ -d "$O/usr/share/kora/models" ]; then
  sudo mkdir -p /usr/share/kora/models
  sudo cp -a "$O/usr/share/kora/models/." /usr/share/kora/models/
fi
sudo chown -R root:root /usr/share/kora
for d in /usr/share/kora/ru-module /usr/share/kora/models /usr/share/kora/icons; do
  if [ -d "$d" ]; then
    sudo chmod 0755 "$d"
    sudo find "$d" -type f -exec chmod 0644 {} +
  fi
done
sudo find /usr/share/kora/ru-module -type f -name '*.sh' -exec chmod 0755 {} +
if [ -f "$O/usr/share/applications/kora-code.desktop" ]; then
  sudo mkdir -p /usr/share/applications
  sudo install -m 0644 "$O/usr/share/applications/kora-code.desktop" /usr/share/applications/kora-code.desktop
fi
sudo cp "$O/usr/share/wayland-sessions/kora.desktop" /usr/share/wayland-sessions/

sudo mkdir -p /etc/udev/rules.d /etc/fonts /etc/sysctl.d /etc/default /etc/systemd/system /etc/systemd/user
sudo cp "$O/etc/udev/rules.d/90-kora-backlight.rules" /etc/udev/rules.d/
sudo udevadm control --reload-rules 2>/dev/null || true
sudo udevadm trigger -s backlight || true
sudo cp -n "$O/etc/fonts/local.conf" /etc/fonts/local.conf 2>/dev/null || true

sudo install -m 0644 "$O/etc/sysctl.d/99-kora-memory.conf" /etc/sysctl.d/99-kora-memory.conf
sudo sysctl -p /etc/sysctl.d/99-kora-memory.conf >/dev/null 2>&1 || true

sudo install -m 0644 "$O/etc/default/zramswap" /etc/default/zramswap
sudo install -m 0644 "$O/etc/systemd/system/kora-zram.service" /etc/systemd/system/kora-zram.service

sudo cp -a "$O/etc/systemd/user/." /etc/systemd/user/
sudo chown -R root:root /etc/systemd/user
sudo chmod 0755 /etc/systemd/user
sudo find /etc/systemd/user -maxdepth 1 -type f -exec chmod 0644 {} +

sudo systemctl daemon-reload >/dev/null 2>&1 || true
sudo systemctl restart zramswap.service >/dev/null 2>&1 || true
sudo systemctl enable --now kora-zram.service >/dev/null 2>&1 || true
if [ ! -e ~/.config/kora/ru-module.enabled ]; then
  sudo systemctl disable --now pcscd.socket pcscd.service >/dev/null 2>&1 || true
  sudo systemctl mask pcscd.service pcscd.socket >/dev/null 2>&1 || true
fi
systemctl --user daemon-reload >/dev/null 2>&1 || true

say "настраиваю ваш профиль (старые настройки сохраню в ~/.config/kora-backup)"
B=~/.config/kora-backup/$(date +%Y%m%d-%H%M%S); mkdir -p "$B"
for d in hypr labwc waybar foot mako wofi mpv mimeapps.list; do [ -e ~/.config/$d ] && mv ~/.config/$d "$B/"; done
cp -a "$O/etc/skel/.config/." ~/.config/
python3 - <<'P'
import json, os
p = os.path.expanduser('~/.config/waybar/dock.json')
with open(p, encoding='utf-8') as f:
    j = json.load(f)
j['modules-center'] = [m for m in j['modules-center'] if m != 'image#install']
j.pop('image#install', None)
with open(p, 'w', encoding='utf-8') as f:
    json.dump(j, f, ensure_ascii=False, indent=1)
P
kora-theme night --noapply

say "готово! Выйдите из системы и на экране входа выберите сеанс «Kora» (значок шестерёнки или меню сеансов)."
say "вернуть прежний вид: выберите старый сеанс; ваши настройки лежат в $B"
