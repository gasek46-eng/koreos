#!/bin/bash
# Build USB/DVD-bootable ISO (amd64: BIOS + UEFI hybrid; arm64: UEFI-only GPT)
# Usage: ./mkiso.sh [output.iso] [iso_root_dir]
set -euo pipefail

VERSION=${KORA_VERSION:-0.5.0}
ARCH=${KORA_ARCH:-amd64}
case "$ARCH" in
  amd64|arm64) ;;
  *) echo "Unsupported KORA_ARCH: $ARCH (expected amd64 or arm64)" >&2; exit 1 ;;
esac

OUT=${1:-${OUT:-$PWD/kora-os-$VERSION-$ARCH.iso}}
I=${2:-${ISO_DIR:-${WORK:-/var/tmp/kora-build}/iso}}

[ -d "$I/casper" ] || { echo "ISO root missing $I/casper" >&2; exit 1; }
[ -f "$I/boot/grub/grub.cfg" ] || { echo "ISO root missing $I/boot/grub/grub.cfg" >&2; exit 1; }

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

printf 'search --no-floppy --set=root --file /casper/vmlinuz\nset prefix=($root)/boot/grub\nconfigfile $prefix/grub.cfg\n' > "$T/embed.cfg"
GRUB_MODS=(part_gpt part_msdos iso9660 fat search search_fs_file normal configfile linux echo test all_video gfxterm)

mkfs.vfat -C "$T/efi.img" 4096 >/dev/null
mmd -i "$T/efi.img" ::/EFI ::/EFI/BOOT
mkdir -p "$(dirname "$OUT")"

if [ "$ARCH" = "amd64" ]; then
  I386_MOD_DIR=/usr/lib/grub/i386-pc
  [ -d "$I386_MOD_DIR" ] || I386_MOD_DIR=${GRUB_I386_DIR:-${WORK:-/var/tmp/kora-build}/root/usr/lib/grub/i386-pc}
  [ -d "$I386_MOD_DIR" ] || { echo "Missing i386-pc GRUB modules directory: $I386_MOD_DIR" >&2; exit 1; }
  X86_64_MOD_DIR=/usr/lib/grub/x86_64-efi
  [ -d "$X86_64_MOD_DIR" ] || X86_64_MOD_DIR=${GRUB_X86_64_DIR:-${WORK:-/var/tmp/kora-build}/root/usr/lib/grub/x86_64-efi}
  [ -d "$X86_64_MOD_DIR" ] || { echo "Missing x86_64-efi GRUB modules directory: $X86_64_MOD_DIR" >&2; exit 1; }

  grub-mkimage -O i386-pc-eltorito -d "$I386_MOD_DIR" -o "$T/eltorito.img" -p /boot/grub -c "$T/embed.cfg" biosdisk "${GRUB_MODS[@]}"
  grub-mkimage -O x86_64-efi -d "$X86_64_MOD_DIR" -o "$T/BOOTX64.EFI" -p /boot/grub -c "$T/embed.cfg" "${GRUB_MODS[@]}" efi_gop efi_uga

  mkdir -p "$I/boot/grub/i386-pc"
  cp "$T/eltorito.img" "$I/boot/grub/i386-pc/"
  mcopy -i "$T/efi.img" "$T/BOOTX64.EFI" ::/EFI/BOOT/

  xorriso -as mkisofs -r -V KORA -J -joliet-long -l -o "$OUT" \
    --grub2-mbr "$I386_MOD_DIR/boot_hybrid.img" -partition_offset 16 --mbr-force-bootable \
    -append_partition 2 28732ac11ff8d211ba4b00a0c93ec93b "$T/efi.img" -appended_part_as_gpt \
    -c boot.catalog -b boot/grub/i386-pc/eltorito.img -no-emul-boot -boot-load-size 4 -boot-info-table --grub2-boot-info \
    -eltorito-alt-boot -e '--interval:appended_partition_2:::' -no-emul-boot "$I"
else
  ARM64_MOD_DIR=/usr/lib/grub/arm64-efi
  [ -d "$ARM64_MOD_DIR" ] || ARM64_MOD_DIR=${GRUB_ARM64_DIR:-${WORK:-/var/tmp/kora-build}/root/usr/lib/grub/arm64-efi}
  [ -d "$ARM64_MOD_DIR" ] || { echo "Missing arm64-efi GRUB modules directory: $ARM64_MOD_DIR" >&2; exit 1; }

  grub-mkimage -O arm64-efi -o "$T/BOOTAA64.EFI" -d "$ARM64_MOD_DIR" -p /boot/grub -c "$T/embed.cfg" "${GRUB_MODS[@]}" efi_gop
  mcopy -i "$T/efi.img" "$T/BOOTAA64.EFI" ::/EFI/BOOT/

  xorriso -as mkisofs -r -V KORA -J -joliet-long -l -o "$OUT" \
    -append_partition 2 28732ac11ff8d211ba4b00a0c93ec93b "$T/efi.img" -appended_part_as_gpt \
    -e '--interval:appended_partition_2:::' -no-emul-boot "$I"
fi

(cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
ls -lh "$OUT" "$OUT.sha256"
