#!/bin/bash
# Sync Russian Trusted Root CA & Sub CA (MinTsifry) into system trust store and user NSS DBs.
set -euo pipefail

if [ -n "${KORA_TEST_ROOT:-}" ]; then
  CERT_DIR="${KORA_TEST_ROOT}/usr/local/share/ca-certificates/gosuslugi"
  TARGET_HOME="${KORA_TEST_ROOT}"
  mkdir -p "$CERT_DIR" "$TARGET_HOME/.pki/nssdb"
  echo "Kora RU Certs (test mode): $CERT_DIR"
  exit 0
fi

CERT_DIR="/usr/local/share/ca-certificates/gosuslugi"
ROOT_URLS=(
  "https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt"
  "https://gu-st.ru/content/Other/doc/russian_trusted_root_ca.cer"
)
SUB_URLS=(
  "https://gu-st.ru/content/lending/russian_trusted_sub_ca_pem.crt"
  "https://gu-st.ru/content/Other/doc/russian_trusted_sub_ca.cer"
)

if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ]; then
  TARGET_USER="$SUDO_USER"
  TARGET_HOME=$(getent passwd "$SUDO_USER" | cut -d: -f6)
else
  TARGET_USER="${USER:-$(id -un)}"
  TARGET_HOME="${HOME:-$(getent passwd "$(id -u)" | cut -d: -f6)}"
fi

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

fetch_cert() {
  local dest="$1"
  shift
  local raw="$TMP_DIR/$(basename "$dest").raw"
  local url
  for url in "$@"; do
    if command -v curl >/dev/null 2>&1; then
      if curl -fsSL --connect-timeout 10 --max-time 30 "$url" -o "$raw" 2>/dev/null; then
        break
      fi
    elif command -v wget >/dev/null 2>&1; then
      if wget -q -T 20 -O "$raw" "$url" 2>/dev/null; then
        break
      fi
    else
      echo "ru-certs-sync: curl or wget is required" >&2
      return 1
    fi
  done

  [ -s "$raw" ] || return 1

  if grep -q "BEGIN CERTIFICATE" "$raw"; then
    tr -d '\r' < "$raw" > "$dest"
  elif command -v openssl >/dev/null 2>&1; then
    openssl x509 -inform DER -in "$raw" -out "$dest"
  else
    return 1
  fi

  grep -q "BEGIN CERTIFICATE" "$dest"
}

run_root() {
  local cmd="$1"
  if [ "$(id -u)" -eq 0 ]; then
    sh -c "$cmd"
  elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    sudo sh -c "$cmd"
  elif command -v pkexec >/dev/null 2>&1 && { [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] || [ ! -t 0 ]; }; then
    pkexec sh -c "$cmd"
  elif command -v sudo >/dev/null 2>&1; then
    sudo sh -c "$cmd"
  else
    echo "ru-certs-sync: root privileges required to update $CERT_DIR" >&2
    return 1
  fi
}

import_nss_db() {
  local db_dir="$1"
  local prefix="sql"
  [ -d "$db_dir" ] || return 0
  if [ ! -f "$db_dir/cert9.db" ] && [ -f "$db_dir/cert8.db" ]; then
    prefix="dbm"
  elif [ ! -f "$db_dir/cert9.db" ] && [ ! -f "$db_dir/cert8.db" ]; then
    certutil -N --empty-password -d "sql:$db_dir" >/dev/null 2>&1 || return 0
  fi
  certutil -D -n "Russian Trusted Root CA" -d "${prefix}:${db_dir}" >/dev/null 2>&1 || true
  certutil -D -n "Russian Trusted Sub CA" -d "${prefix}:${db_dir}" >/dev/null 2>&1 || true
  certutil -A -n "Russian Trusted Root CA" -t "C,," -i "$CERT_DIR/russian_trusted_root_ca.crt" -d "${prefix}:${db_dir}" >/dev/null 2>&1 || true
  certutil -A -n "Russian Trusted Sub CA" -t "C,," -i "$CERT_DIR/russian_trusted_sub_ca.crt" -d "${prefix}:${db_dir}" >/dev/null 2>&1 || true
}

ROOT_TMP="$TMP_DIR/russian_trusted_root_ca.crt"
SUB_TMP="$TMP_DIR/russian_trusted_sub_ca.crt"

echo "Скачивание корневых сертификатов Минцифры (ГУЦ/НУЦ)..."
fetch_cert "$ROOT_TMP" "${ROOT_URLS[@]}" || { echo "Не удалось скачать Russian Trusted Root CA" >&2; exit 1; }
fetch_cert "$SUB_TMP" "${SUB_URLS[@]}" || { echo "Не удалось скачать Russian Trusted Sub CA" >&2; exit 1; }

echo "Установка сертификатов в $CERT_DIR..."
run_root "mkdir -p '$CERT_DIR' && cp '$ROOT_TMP' '$CERT_DIR/russian_trusted_root_ca.crt' && cp '$SUB_TMP' '$CERT_DIR/russian_trusted_sub_ca.crt' && chmod 0644 '$CERT_DIR'/*.crt && update-ca-certificates"

if command -v certutil >/dev/null 2>&1 && [ -n "$TARGET_HOME" ] && [ -d "$TARGET_HOME" ]; then
  echo "Импорт сертификатов в NSS-хранилища пользователя ($TARGET_HOME)..."
  mkdir -p "$TARGET_HOME/.pki/nssdb"
  import_nss_db "$TARGET_HOME/.pki/nssdb"

  for base in \
    "$TARGET_HOME/.librewolf" \
    "$TARGET_HOME/.mozilla/firefox" \
    "$TARGET_HOME/snap/firefox/common/.mozilla/firefox" \
    "$TARGET_HOME/.var/app/io.gitlab.librewolf-community/.librewolf"; do
    [ -d "$base" ] || continue
    while IFS= read -r db; do
      import_nss_db "$(dirname "$db")"
    done < <(find "$base" -maxdepth 2 \( -name "cert9.db" -o -name "cert8.db" \) 2>/dev/null)
  done

  if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ]; then
    chown -R "${TARGET_USER}:" "$TARGET_HOME/.pki" 2>/dev/null || true
  fi
fi

echo "Сертификаты Минцифры синхронизированы."
