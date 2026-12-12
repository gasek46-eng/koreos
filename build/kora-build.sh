#!/bin/bash
# Kora OS — one-command build from scratch.
#   sudo ./kora-build.sh [output.iso]
# Needs: Ubuntu/Debian host with debootstrap squashfs-tools xorriso grub-pc-bin grub-efi-amd64-bin mtools dosfstools (plus qemu-user-static for arm64)
set -euo pipefail
VERSION=${KORA_VERSION:-0.5.0}
ARCH=${KORA_ARCH:-amd64}
case "$ARCH" in
  amd64|arm64) ;;
  *) echo "Unsupported KORA_ARCH: $ARCH (expected amd64 or arm64)" >&2; exit 1 ;;
esac
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-/var/tmp/kora-build}
OUT=${1:-$PWD/kora-os-$VERSION-$ARCH.iso}
SUITE=${KORA_SUITE:-noble}           # Ubuntu 24.04 LTS -> Linux 6.8 LTS kernel for CryptoPro DKMS compatibility
# Optional: set KORA_KERNEL=7.0 to use the newer HWE/7.0 kernel line instead of 6.8 LTS (or set KORA_SUITE=resolute)
KERNEL=${KORA_KERNEL:-6.8}
if [ -n "${KORA_MIRROR:-}" ]; then
  MIRROR="$KORA_MIRROR"
elif [ "$ARCH" = "arm64" ]; then
  MIRROR="http://ports.ubuntu.com/ubuntu-ports"
else
  MIRROR="http://archive.ubuntu.com/ubuntu"
fi
SEC_MIRROR="http://security.ubuntu.com/ubuntu"
if [ "$ARCH" = "arm64" ]; then
  SEC_MIRROR="$MIRROR"
fi
R=$WORK/root
I=$WORK/iso

KERNEL_PKGS=(linux-generic linux-headers-generic)
if [ "$KERNEL" = "7.0" ] && [ "$SUITE" = "noble" ]; then
  KERNEL_PKGS=(linux-generic-hwe-24.04 linux-headers-generic-hwe-24.04)
fi

PKGS=(
  # base, live, installer
  "${KERNEL_PKGS[@]}" casper systemd-sysv sudo dbus-user-session polkitd network-manager wpasupplicant network-manager-gnome gcc libc6-dev make ca-certificates curl wget rfkill iw pciutils usbutils
  calamares squashfs-tools rsync gdisk parted btrfs-progs timeshift inotify-tools dosfstools grub2-common efibootmgr zram-tools
  plymouth plymouth-theme-spinner lightdm lightdm-gtk-greeter xserver-xorg-core xserver-xorg-input-libinput
  # ru-module open base (pcscd stays disabled/masked by default: 0 MB RAM until enabled)
  pcscd libccid libpcsclite1 libnss3-tools
  # desktop
  xdg-desktop-portal-gtk labwc xwayland
  waybar wofi swaybg swaylock swayidle mako-notifier foot wlsunset grim slurp wl-clipboard libnotify-bin wdisplays
  pipewire pipewire-pulse wireplumber bluez blueman brightnessctl power-profiles-daemon upower
  # look
  fonts-inter fonts-noto-core fonts-noto-color-emoji fonts-materialdesignicons-webfont papirus-icon-theme breeze-cursor-theme
  gnome-themes-extra libglib2.0-bin dconf-gsettings-backend dconf-service
  # apps
  nautilus epiphany-browser gnome-calculator gnome-text-editor file-roller mpv extrepo
  python3-gi gir1.2-gtk-4.0 gir1.2-adw-1
  # graphics, firmware
  libgl1-mesa-dri libegl-mesa0 mesa-vulkan-drivers mesa-va-drivers wireless-regdb
  # language
  language-pack-ru language-pack-gnome-ru locales
)
OPTIONAL=(grub-btrfs adw-gtk3 papers loupe evince eog wlrctl cliphist wayfire)   # installed when available in the archive
if [ "$ARCH" = "amd64" ]; then
  PKGS+=(grub-pc-bin grub-efi-amd64-bin intel-media-va-driver i965-va-driver torbrowser-launcher)
else
  PKGS+=(grub-efi-arm64-bin)
  OPTIONAL+=(torbrowser-launcher)
fi
if [ "$SUITE" != "noble" ]; then
  PKGS+=(
    hyprland hyprlock hypridle xdg-desktop-portal-hyprland qt6-wayland
    linux-firmware-intel-wireless linux-firmware-intel-graphics linux-firmware-realtek linux-firmware-qualcomm-wireless
    linux-firmware-mediatek linux-firmware-broadcom-wireless linux-firmware-amd-graphics
  )
  OPTIONAL+=(qtwayland5)
else
  PKGS+=(qtwayland5 linux-firmware)
  OPTIONAL+=(hyprland hyprlock hypridle xdg-desktop-portal-hyprland qt6-wayland)
fi

log() { echo -e "\n\033[1;35m==> $*\033[0m"; }
mounts() { for d in dev dev/pts proc sys run; do mountpoint -q "$R/$d" || mount --bind "/$d" "$R/$d"; done; }
umounts() { for d in run sys proc dev/pts dev; do while mountpoint -q "$R/$d"; do umount -l "$R/$d" 2>/dev/null || break; done; done; }
trap umounts EXIT

if [ "${KORA_RESUME_STAGE3:-0}" != "1" ]; then
[ -e "/usr/share/debootstrap/scripts/$SUITE" ] || ln -s gutsy "/usr/share/debootstrap/scripts/$SUITE"
log "1/6 Base system ($SUITE, $ARCH, kernel $KERNEL)"
umounts
rm -rf "$WORK"
mkdir -p "$R" "$I/casper" "$I/boot/grub"
DEBOOTSTRAP_OPTS=(--arch="$ARCH" --components=main,restricted,universe,multiverse)
if [ -n "${DEBOOTSTRAP_CACHE:-}" ]; then
  mkdir -p "$DEBOOTSTRAP_CACHE"
  DEBOOTSTRAP_OPTS+=(--cache-dir="$DEBOOTSTRAP_CACHE")
fi
HOST_ARCH=$(dpkg --print-architecture 2>/dev/null || echo "$ARCH")
if [ "$ARCH" != "$HOST_ARCH" ]; then
  debootstrap "${DEBOOTSTRAP_OPTS[@]}" --foreign "$SUITE" "$R" "$MIRROR"
  mkdir -p "$R/proc"
  mountpoint -q "$R/proc" || mount --bind /proc "$R/proc"
  sed -i 's/^setup_proc () {/setup_proc () {\n\t[ -e "$TARGET\/proc\/self\/exe" ] \&\& return 0/' "$R/debootstrap/functions"
  chroot "$R" /debootstrap/debootstrap --second-stage
else
  debootstrap "${DEBOOTSTRAP_OPTS[@]}" "$SUITE" "$R" "$MIRROR"
fi
cat > "$R/etc/apt/sources.list" <<EOF
deb $MIRROR $SUITE main restricted universe multiverse
deb $MIRROR $SUITE-updates main restricted universe multiverse
deb $SEC_MIRROR $SUITE-security main restricted universe multiverse
EOF
rm -f "$R"/etc/apt/sources.list.d/*.sources 2>/dev/null || true
echo 'Acquire::Retries "10";' > "$R/etc/apt/apt.conf.d/80retries"
rm -f "$R/etc/resolv.conf"
cp -L /etc/resolv.conf "$R/etc/resolv.conf"   # DNS inside the chroot during the build
mounts

log "2/6 Packages"
chroot "$R" bash -euo pipefail -c "
export DEBIAN_FRONTEND=noninteractive
apt-get update
for i in 1 2 3 4; do
  if apt-get install -y --no-install-recommends ${PKGS[*]}; then break; fi
  if [ \$i -eq 4 ]; then exit 1; fi
  echo retry \$i; sleep 20; apt-get update || true
done
dpkg -s labwc casper pcscd zram-tools network-manager wpasupplicant >/dev/null
if [ '$SUITE' != noble ]; then dpkg -s hyprland >/dev/null; fi
for p in ${OPTIONAL[*]}; do
  if apt-cache show \"\$p\" >/dev/null 2>&1; then
    apt-get install -y --no-install-recommends \"\$p\" || true
  fi
done
"
else
  mkdir -p "$I/casper" "$I/boot/grub"
  mounts
fi

log "3/6 Kora files"
cp -a "$HERE/overlay/." "$R/"
if [ -d "$HERE/../src/kora-cheetah" ]; then
  rm -rf "$R/tmp/kora-cheetah-src"
  cp -a "$HERE/../src/kora-cheetah" "$R/tmp/kora-cheetah-src"
fi
rm -rf "$R/usr/local/bin/__pycache__"
find "$R/usr/local/bin" -maxdepth 1 -type f -exec chmod 0755 {} +
for d in "$R/usr/share/kora/ru-module" "$R/usr/share/kora/models" "$R/usr/share/kora/icons"; do
  if [ -d "$d" ]; then
    chmod 0755 "$d"
    find "$d" -type f -exec chmod 0644 {} +
  fi
done
[ -d "$R/usr/share/kora/ru-module" ] && find "$R/usr/share/kora/ru-module" -type f -name '*.sh' -exec chmod 0755 {} +
if [ -d "$R/usr/share/applications" ]; then
  chmod 0755 "$R/usr/share/applications"
  find "$R/usr/share/applications" -maxdepth 1 -type f -name 'kora-*.desktop' -exec chmod 0644 {} +
fi
if [ -d "$R/etc/systemd/user" ]; then
  chmod 0755 "$R/etc/systemd/user"
  find "$R/etc/systemd/user" -maxdepth 1 -type f -exec chmod 0644 {} +
fi
chmod 0644 "$R/etc/sysctl.d/99-kora-memory.conf" "$R/etc/default/zramswap"
[ -d "$R/etc/netplan" ] && find "$R/etc/netplan" -maxdepth 1 -type f -name '*.yaml' -exec chmod 0600 {} +
[ -d "$R/etc/NetworkManager/conf.d" ] && find "$R/etc/NetworkManager/conf.d" -maxdepth 1 -type f -name '*.conf' -exec chmod 0644 {} +
[ -d "$R/etc/polkit-1/rules.d" ] && find "$R/etc/polkit-1/rules.d" -maxdepth 1 -type f -name '*.rules' -exec chmod 0644 {} +
find "$R/etc/systemd/system" -maxdepth 1 -type f -name '*.service' -exec chmod 0644 {} +
echo "Kora OS $VERSION" > "$R/etc/kora-release"
cp "$R/usr/share/kora/logo-256.png" "$R/usr/share/plymouth/themes/spinner/bgrt-fallback.png"
python3 -c "from PIL import Image; Image.new('RGBA',(1,1)).save('$R/usr/share/plymouth/themes/spinner/watermark.png')" 2>/dev/null || true
mkdir -p "$R/etc/calamares/branding/kora" && cp "$R/usr/share/kora/logo-256.png" "$R/etc/calamares/branding/kora/logo.png"
cp "$R/usr/share/kora/wallpapers/night.jpg" "$R/etc/calamares/branding/kora/slide.png"

log "4/6 Configure"
chroot "$R" bash -euo pipefail <<'C'
export DEBIAN_FRONTEND=noninteractive
chown root:root /usr /usr/local /usr/share /usr/share/applications /etc /etc/systemd /etc/systemd/system \
  /etc/udev /etc/apt /etc/apt/apt.conf.d /etc/sysctl.d /etc/default 2>/dev/null || true
chown -R root:root /usr/local/bin /usr/share/kora /usr/share/wayland-sessions \
  /usr/share/applications/kora-*.desktop /etc/systemd/user /etc/systemd/system/kora-*.service \
  /etc/sysctl.d/99-kora-memory.conf /etc/default/zramswap /etc/udev/rules.d /etc/skel \
  /etc/lightdm /etc/fonts /etc/calamares /etc/netplan /etc/NetworkManager /etc/polkit-1/rules.d /etc/apt/apt.conf.d/80kora-snapshot 2>/dev/null || true
echo kora > /etc/hostname
sed -i 's/^# *ru_RU.UTF-8/ru_RU.UTF-8/' /etc/locale.gen; locale-gen ru_RU.UTF-8 en_US.UTF-8 >/dev/null
echo LANG=ru_RU.UTF-8 > /etc/default/locale
ln -sf /usr/share/zoneinfo/Europe/Moscow /etc/localtime; echo Europe/Moscow > /etc/timezone
printf 'GRUB_DEFAULT=0\nGRUB_TIMEOUT=1\nGRUB_TIMEOUT_STYLE=hidden\nGRUB_DISTRIBUTOR="Kora OS"\nGRUB_CMDLINE_LINUX_DEFAULT="quiet splash loglevel=3 zswap.enabled=0"\nGRUB_CMDLINE_LINUX=""\n' > /etc/default/grub
sed -i 's/^PRETTY_NAME=.*/PRETTY_NAME="Kora OS"/' /usr/lib/os-release; echo 'Kora OS \l' > /etc/issue
ln -sf /lib/systemd/system/lightdm.service /etc/systemd/system/display-manager.service
systemctl enable kora-live-pass.service kora-zram.service >/dev/null 2>&1 || true
systemctl enable NetworkManager.service wpa_supplicant.service >/dev/null 2>&1 || true
systemctl disable systemd-networkd.service systemd-networkd.socket >/dev/null 2>&1 || true
systemctl enable zramswap.service >/dev/null 2>&1 || true
# RU smartcard stack stays disabled/masked until user enables RU module (0 MB RAM)
systemctl disable pcscd.service pcscd.socket >/dev/null 2>&1 || true
systemctl mask pcscd.service pcscd.socket >/dev/null 2>&1 || true
# fast boot: drop services a desktop user does not need at startup
systemctl mask NetworkManager-wait-online.service systemd-networkd-wait-online.service apt-daily.timer apt-daily-upgrade.timer \
  motd-news.timer man-db.timer e2scrub_all.timer e2scrub_reap.service fstrim.timer ModemManager.service >/dev/null 2>&1 || true
chmod -x /etc/update-motd.d/* 2>/dev/null || true
# defaults for every new user (live user is created from /etc/skel at boot)
HOME=/etc/skel sh -c 'kora-theme night --noapply' || true
if [ -d /tmp/kora-cheetah-src ]; then
  make -C /tmp/kora-cheetah-src clean install
  /usr/local/bin/kora-cheetah --self-test >/dev/null
  rm -rf /tmp/kora-cheetah-src
fi
update-initramfs -u -k all
apt-get clean; rm -rf /var/lib/apt/lists/* /var/cache/apt/*.bin /tmp/*
ln -sf ../run/systemd/resolve/stub-resolv.conf /etc/resolv.conf
C
umounts

log "5/6 Squashfs"
cp "$(ls -1v "$R"/boot/vmlinuz-* | tail -n1)" "$I/casper/vmlinuz"
cp "$(ls -1v "$R"/boot/initrd.img-* | tail -n1)" "$I/casper/initrd"
mksquashfs "$R" "$I/casper/filesystem.squashfs" -comp zstd -Xcompression-level "${KORA_ZSTD_LEVEL:-15}" -b 1M -noappend -quiet -wildcards -e 'proc/*' 'sys/*' 'dev/*' 'run/*' 'tmp/*'
P="boot=casper persistent noprompt noeject live-media=/dev/disk/by-label/KORA username=kora hostname=kora zswap.enabled=0"
cat > "$I/boot/grub/grub.cfg" <<G
set timeout=2
menuentry "Kora OS" { linux /casper/vmlinuz $P quiet splash loglevel=3
  initrd /casper/initrd }
menuentry "Kora OS (безопасная графика / safe graphics)" { linux /casper/vmlinuz $P nomodeset
  initrd /casper/initrd }
menuentry "Kora OS (автопоиск носителя / auto-detect media)" { linux /casper/vmlinuz boot=casper noprompt noeject username=kora hostname=kora zswap.enabled=0 quiet splash
  initrd /casper/initrd }
G

if [ "$ARCH" = "amd64" ]; then
  log "6/6 Bootable ISO (UEFI + BIOS, USB + DVD, $ARCH)"
else
  log "6/6 Bootable ISO (UEFI, USB + DVD, $ARCH)"
fi
KORA_VERSION="$VERSION" KORA_ARCH="$ARCH" GRUB_I386_DIR="$R/usr/lib/grub/i386-pc" GRUB_X86_64_DIR="$R/usr/lib/grub/x86_64-efi" GRUB_ARM64_DIR="$R/usr/lib/grub/arm64-efi" bash "$HERE/mkiso.sh" "$OUT" "$I"
log "Done: $OUT ($(du -h "$OUT" | cut -f1))"
