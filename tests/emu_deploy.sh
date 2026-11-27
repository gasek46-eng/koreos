#!/bin/bash
# Idempotent non-interactive deployment of Kora OS v0.4 into an Ubuntu 24.04 LTS VM.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
OVERLAY_DIR="$REPO_ROOT/build/overlay"

log() { printf '\n==> %s\n' "$*"; }

if [ "$(id -u)" -ne 0 ]; then
  echo "Error: run with sudo (e.g. sudo bash $0)" >&2
  exit 1
fi

[ -d "$OVERLAY_DIR" ] || { echo "Error: overlay directory not found: $OVERLAY_DIR" >&2; exit 1; }

# 1. Target user resolution
TARGET_USER=${SUDO_USER:-$(id -un)}
TARGET_HOME=$(getent passwd "$TARGET_USER" | cut -d: -f6)
TARGET_GROUP=$(id -gn "$TARGET_USER" 2>/dev/null || echo "$TARGET_USER")
TARGET_UID=$(id -u "$TARGET_USER")

if [ -z "$TARGET_USER" ] || [ -z "$TARGET_HOME" ] || [ ! -d "$TARGET_HOME" ]; then
  echo "Error: could not resolve home directory for user '$TARGET_USER' ($TARGET_HOME)" >&2
  exit 1
fi

log "Deploying Kora OS v0.4 for user '$TARGET_USER' ($TARGET_HOME)"

# 2-3. Non-interactive APT update & core packages
export DEBIAN_FRONTEND=noninteractive
APT_OPTS=(
  -y
  --no-install-recommends
  -o DPkg::Lock::Timeout=60
  -o Dpkg::Options::=--force-confdef
  -o Dpkg::Options::=--force-confold
)

CORE_PKGS=(
  labwc waybar wofi mako-notifier foot wlsunset
  pipewire pipewire-pulse wireplumber libnotify-bin wl-clipboard
  pcscd libccid libpcsclite1 libnss3-tools zram-tools
  python3-gi gir1.2-gtk-4.0 gir1.2-adw-1 sqlite3
  ca-certificates curl rfkill pciutils usbutils dbus-user-session
)

log "Updating apt metadata and installing core packages"
apt-get update -qq -o DPkg::Lock::Timeout=60
apt-get install "${APT_OPTS[@]}" "${CORE_PKGS[@]}"

# 4. Best-effort optional packages (per-package so unavailable ones do not block others)
OPTIONAL_PKGS=(
  "linux-modules-extra-$(uname -r)"
  hyprland hypridle hyprlock adw-gtk3
  brightnessctl power-profiles-daemon upower
)

log "Installing available optional packages"
for pkg in "${OPTIONAL_PKGS[@]}"; do
  if apt-cache show "$pkg" >/dev/null 2>&1; then
    apt-get install "${APT_OPTS[@]}" "$pkg" || true
  fi
done

# 5. Overlay Kora files onto / without overwriting ownership of existing system directories
log "Overlaying $OVERLAY_DIR onto /"
cp -a --no-preserve=ownership,xattr,context "$OVERLAY_DIR/." /
rm -rf /usr/local/bin/__pycache__
chmod +x /usr/local/bin/kora-* /usr/local/bin/brightnessctl /usr/share/kora/ru-module/*.sh 2>/dev/null || true
chmod 0644 \
  /etc/sysctl.d/99-kora-memory.conf \
  /etc/default/zramswap \
  /etc/systemd/system/kora-*.service \
  /etc/systemd/user/kora-* \
  /etc/udev/rules.d/90-kora-backlight.rules 2>/dev/null || true
chown -R root:root /usr/share/kora /etc/skel/.config /etc/calamares /etc/lightdm 2>/dev/null || true
chown root:root \
  /usr/local/bin/kora-* /usr/local/bin/brightnessctl \
  /usr/share/wayland-sessions/kora.desktop \
  /etc/sysctl.d/99-kora-memory.conf /etc/default/zramswap \
  /etc/systemd/system/kora-*.service /etc/systemd/user/kora-* \
  /etc/udev/rules.d/90-kora-backlight.rules \
  /etc/fonts/local.conf /etc/apt/apt.conf.d/80kora-snapshot 2>/dev/null || true
udevadm control --reload-rules 2>/dev/null || true

# 6. User config defaults & theme initialization
log "Applying /etc/skel/.config to $TARGET_HOME/.config"
mkdir -p "$TARGET_HOME/.config"
cp -a /etc/skel/.config/. "$TARGET_HOME/.config/"
rm -f "$TARGET_HOME/.config/kora/ru-module.enabled" /etc/udev/rules.d/99-kora-crypto-tokens.rules
chown -R "$TARGET_USER:$TARGET_GROUP" "$TARGET_HOME/.config"
sudo -u "$TARGET_USER" env HOME="$TARGET_HOME" XDG_CONFIG_HOME="$TARGET_HOME/.config" \
  kora-theme night --noapply || true

# 7. Memory sysctl tuning & zram swap
log "Applying memory sysctl and zram configuration"
sysctl -p /etc/sysctl.d/99-kora-memory.conf || sysctl --system || true
modprobe zram || true
systemctl daemon-reload
systemctl enable zramswap.service >/dev/null 2>&1 || true
systemctl restart zramswap.service >/dev/null 2>&1 || true
systemctl enable --now kora-zram.service >/dev/null 2>&1 || true
if [ -b /dev/zram0 ] && ! grep -q '^/dev/zram' /proc/swaps 2>/dev/null; then
  systemctl restart kora-zram.service >/dev/null 2>&1 || true
fi

# 8. Keep pcscd disabled & stopped by default (0 MB RAM when RU module is off)
log "Disabling pcscd.service and pcscd.socket by default"
systemctl disable --now pcscd.service pcscd.socket 2>/dev/null || true

# 9. Enable systemd user linger & reload user unit definitions if active
log "Enabling systemd user linger for $TARGET_USER"
loginctl enable-linger "$TARGET_USER" || true
sudo -u "$TARGET_USER" env \
  XDG_RUNTIME_DIR="/run/user/$TARGET_UID" \
  DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$TARGET_UID/bus" \
  systemctl --user daemon-reload 2>/dev/null || true

log "Kora OS deployment finished."
