#!/usr/bin/env bash
# Kora OS v0.5.0 end-to-end verification suite for Ubuntu 24.04 Lima VM.
set -uo pipefail

export PATH="$PATH:/usr/local/bin:/usr/sbin:/sbin"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VERIFY_ALL="$SCRIPT_DIR/verify_all.py"
if [[ ! -f "$VERIFY_ALL" ]]; then
  VERIFY_ALL="/Users/pavelgaskov/Downloads/KoraOS/tests/verify_all.py"
fi

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

# Track temporary state so cleanup leaves VM clean and idempotent
WL_RT=""
WL_CFG=""
LABWC_PID=""
SAMPLE_DIR=""
NIGHT_CREATED=0
REPORT_CREATED=0
SEMANTIC_DB_CREATED=0
RU_MOD_DIRTY=0
PRIVACY_DIRTY=0

KVER="unknown"
MEM_SUMMARY="unknown"
SYSCTL_SUMMARY="unknown"
ZRAM_SUMMARY="unknown"
SLICE_SUMMARY="unknown"
SWARM_RSS_TOTAL_KB=0
declare -a DAEMON_METRICS=()

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf '[PASS] %s\n' "$*"
}

warn() {
  WARN_COUNT=$((WARN_COUNT + 1))
  printf '[WARN] %s\n' "$*"
}

fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf '[FAIL] %s\n' "$*"
}

cleanup() {
  if [[ -n "$LABWC_PID" ]] && kill -0 "$LABWC_PID" 2>/dev/null; then
    kill "$LABWC_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$LABWC_PID" 2>/dev/null || break
      sleep 0.1
    done
    kill -9 "$LABWC_PID" 2>/dev/null || true
    wait "$LABWC_PID" 2>/dev/null || true
  fi
  [[ -n "$WL_RT" ]] && rm -rf "$WL_RT"
  [[ -n "$WL_CFG" ]] && rm -rf "$WL_CFG"

  if [[ -n "$SAMPLE_DIR" && -d "$SAMPLE_DIR" ]]; then
    rm -rf "$SAMPLE_DIR"
    if [[ "$SEMANTIC_DB_CREATED" -eq 1 ]]; then
      rm -f "${XDG_DATA_HOME:-$HOME/.local/share}/kora/semantic.db"*
    else
      kora-semantic-indexer --index --force >/dev/null 2>&1 || true
    fi
  fi

  if [[ "$NIGHT_CREATED" -eq 1 ]]; then
    rm -f "$HOME/.config/kora/night"
    pkill -u "$(id -u)" -x wlsunset 2>/dev/null || true
  fi

  if [[ "$REPORT_CREATED" -eq 1 ]]; then
    rm -f "$HOME/kora-report.txt"
  fi

  if [[ "$RU_MOD_DIRTY" -eq 1 ]]; then
    HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-ru-module disable >/dev/null 2>&1 || true
  fi

  if [[ "$PRIVACY_DIRTY" -eq 1 ]]; then
    HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-privacy disable >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

rpc_call() {
  local sock="$1" payload="$2"
  python3 - "$sock" "$payload" <<'PY'
import json, socket, sys

sock_path, raw_req = sys.argv[1], sys.argv[2]
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.settimeout(10.0)
    s.connect(sock_path)
    s.sendall(raw_req.encode("utf-8") + b"\n")
    buf = bytearray()
    while b"\n" not in buf:
        chunk = s.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
line = bytes(buf).split(b"\n", 1)[0].decode("utf-8", "replace").strip()
if not line:
    raise SystemExit("empty response from socket")
resp = json.loads(line)
print(json.dumps(resp, ensure_ascii=False))
if resp.get("ok") is not True:
    raise SystemExit(f"ok != true: {resp}")
PY
}

check_dock_gosuslugi() {
  local dock_path="$1" expected="$2"
  python3 - "$dock_path" "$expected" <<'PY'
import json, sys

path, expected = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as fh:
    data = json.load(fh)
mc = data.get("modules-center", [])
has_key = "image#gosuslugi" in data
has_mod = isinstance(mc, list) and "image#gosuslugi" in mc
if expected == "present":
    if not (has_key and has_mod):
        raise SystemExit(f"image#gosuslugi missing (key={has_key}, modules-center={has_mod})")
elif expected == "absent":
    if has_key or has_mod:
        raise SystemExit(f"image#gosuslugi still present (key={has_key}, modules-center={has_mod})")
PY
}

# ==============================================================================
# 1. Kernel & Memory
# ==============================================================================
KVER="$(uname -r)"
if [[ "$KVER" == 6.8.* ]]; then
  pass "Kernel: $KVER (6.8.x LTS)"
else
  warn "Kernel: $KVER (expected 6.8.x)"
fi

if read -r mem_total mem_avail < <(free -m | awk '/^Mem:/ {print $2, $7}'); then
  if [[ -n "${mem_total:-}" && -n "${mem_avail:-}" ]]; then
    MEM_SUMMARY="MemTotal=${mem_total}MB MemAvailable=${mem_avail}MB"
    pass "Memory: $MEM_SUMMARY"
  else
    fail "Memory: unable to parse free -m output"
  fi
else
  fail "Memory: free -m failed"
fi

if sysctl_out="$(sysctl -n vm.swappiness vm.vfs_cache_pressure vm.watermark_boost_factor 2>/dev/null)"; then
  read -r swappiness vfs_cp wm_boost <<<"$(printf '%s\n' "$sysctl_out" | tr '\n' ' ')"
  SYSCTL_SUMMARY="swappiness=${swappiness:-?} vfs_cache_pressure=${vfs_cp:-?} watermark_boost_factor=${wm_boost:-?}"
  if [[ "${swappiness:-}" == "180" && "${vfs_cp:-}" == "50" && "${wm_boost:-}" == "0" ]]; then
    pass "sysctl vm tuning: $SYSCTL_SUMMARY"
  else
    fail "sysctl vm tuning mismatch: got ($SYSCTL_SUMMARY), expected (180 / 50 / 0)"
  fi
else
  fail "sysctl vm tuning: failed to read vm.swappiness / vm.vfs_cache_pressure / vm.watermark_boost_factor"
fi

zram_swaps="$(grep -E '^/dev/zram' /proc/swaps 2>/dev/null || true)"
zramctl_info="$(zramctl --noheadings 2>/dev/null | head -n1 | xargs || true)"
if [[ -n "$zram_swaps" ]]; then
  ZRAM_SUMMARY="${zramctl_info:-/dev/zram active}"
  pass "zram swap active: $ZRAM_SUMMARY"
elif ! modinfo zram >/dev/null 2>&1 && [[ ! -d /sys/module/zram ]]; then
  ZRAM_SUMMARY="inactive (zram module absent in kernel $KVER)"
  warn "zram swap inactive: kernel image lacks zram module"
else
  ZRAM_SUMMARY="inactive (module present, swap off)"
  fail "zram module exists but /dev/zram is not active in /proc/swaps"
fi

# ==============================================================================
# 2. Systemd user session + Cgroups v2 + AI Swarm
# ==============================================================================
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"

if systemctl --user daemon-reload 2>/dev/null; then
  pass "systemd --user daemon-reload ok"
else
  fail "systemd --user daemon-reload failed (XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR)"
fi

slice_props="$(systemctl --user show kora-agents.slice -p MemoryHigh -p MemoryMax 2>/dev/null || true)"
mem_high="$(printf '%s\n' "$slice_props" | awk -F= '/^MemoryHigh=/{print $2}')"
mem_max="$(printf '%s\n' "$slice_props" | awk -F= '/^MemoryMax=/{print $2}')"
SLICE_SUMMARY="MemoryHigh=${mem_high:-unset} MemoryMax=${mem_max:-unset}"
if [[ "$mem_high" == "262144000" && "$mem_max" == "367001600" ]]; then
  pass "kora-agents.slice cgroup limits: MemoryHigh=250M ($mem_high) MemoryMax=350M ($mem_max)"
elif [[ -n "$mem_high" && -n "$mem_max" && "$mem_high" != "infinity" && "$mem_max" != "infinity" ]]; then
  pass "kora-agents.slice cgroup limits: $SLICE_SUMMARY"
else
  fail "kora-agents.slice limits missing or unset: $SLICE_SUMMARY"
fi

AI_SERVICES=(kora-agentd.service kora-oom-guard.service kora-doctor-daemon.service)
if systemctl --user restart "${AI_SERVICES[@]}" 2>/dev/null; then
  sleep 1
  for svc in "${AI_SERVICES[@]}"; do
    state="$(systemctl --user is-active "$svc" 2>/dev/null || true)"
    pid="$(systemctl --user show "$svc" -p MainPID --value 2>/dev/null || true)"
    if [[ "$state" == "active" && "$pid" =~ ^[0-9]+$ && "$pid" -gt 0 ]]; then
      rss_kb="$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ' || echo 0)"
      rss_kb="${rss_kb:-0}"
      rss_mb="$(awk -v kb="$rss_kb" 'BEGIN {printf "%.1f", kb/1024}')"
      SWARM_RSS_TOTAL_KB=$((SWARM_RSS_TOTAL_KB + rss_kb))
      DAEMON_METRICS+=("${svc%.service}: active pid=${pid} rss=${rss_kb}KB (${rss_mb}MB)")
      pass "$svc active (pid=$pid, RSS=${rss_kb} KB / ${rss_mb} MB)"
    else
      DAEMON_METRICS+=("${svc%.service}: state=${state:-unknown} pid=${pid:-0}")
      fail "$svc not active (state=${state:-unknown}, pid=${pid:-0})"
    fi
  done
else
  fail "systemctl --user restart ${AI_SERVICES[*]} failed"
fi

SOCK_PATH="$XDG_RUNTIME_DIR/kora-agents.sock"
for _ in $(seq 1 50); do
  [[ -S "$SOCK_PATH" ]] && break
  sleep 0.1
done

if [[ ! -S "$SOCK_PATH" ]]; then
  fail "kora-agents.sock did not appear at $SOCK_PATH"
else
  if status_out="$(kora-agentd --status 2>&1)" && python3 - "$status_out" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("class") != "active":
    raise SystemExit(f"expected class='active', got {d!r}")
PY
  then
    pass "kora-agentd --status Waybar JSON class=active"
  else
    fail "kora-agentd --status check failed: ${status_out:-no output}"
  fi

  if rpc_st="$(rpc_call "$SOCK_PATH" '{"cmd":"status"}' 2>&1)"; then
    pass "JSON-RPC status ok=true"
  else
    fail "JSON-RPC status failed: $rpc_st"
  fi

  [[ ! -e "$HOME/.config/kora/night" ]] && NIGHT_CREATED=1
  if rpc_int="$(rpc_call "$SOCK_PATH" '{"cmd":"intent","query":"включи ночной режим"}' 2>&1)"; then
    pass "JSON-RPC intent (включи ночной режим) ok=true"
  else
    fail "JSON-RPC intent (включи ночной режим) failed: $rpc_int"
  fi
fi

if [[ -r /proc/pressure/memory ]]; then
  oom_out="$(kora-oom-guard --once 2>&1)"
  oom_rc=$?
  psi_line="$(grep '^some ' /proc/pressure/memory | head -n1 || true)"
  if [[ "$oom_rc" -eq 0 && "$oom_out" != *"PSI unavailable"* ]]; then
    pass "kora-oom-guard --once ok (${psi_line:-PSI readable})"
  else
    fail "kora-oom-guard --once failed (rc=$oom_rc): $oom_out"
  fi
else
  warn "/proc/pressure/memory not readable; skipping real PSI validation"
fi

mkdir -p "$HOME/Documents"
SEMANTIC_DB="${XDG_DATA_HOME:-$HOME/.local/share}/kora/semantic.db"
[[ ! -e "$SEMANTIC_DB" ]] && SEMANTIC_DB_CREATED=1
SAMPLE_DIR="$(mktemp -d "$HOME/Documents/kora_emu_verify_XXXXXX")"
SAMPLE_FILE="$SAMPLE_DIR/sample.txt"
cat > "$SAMPLE_FILE" <<'EOF'
KoraOS local semantic verification token KoraVerifyToken42 on Ubuntu Linux with zram and Wayland.
EOF

if idx_out="$(kora-semantic-indexer --index --force 2>&1)" && python3 - "$idx_out" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if not d.get("ok") or d.get("skipped") is not False or int(d.get("total_files", 0)) < 1:
    raise SystemExit(f"unexpected index output: {d}")
PY
then
  if qry_out="$(kora-semantic-indexer --query "KoraVerifyToken42" 2>&1)" && python3 - "$qry_out" "$SAMPLE_FILE" <<'PY'
import json, os, sys
rows = json.loads(sys.argv[1])
target = os.path.realpath(sys.argv[2])
if not isinstance(rows, list) or not any(os.path.realpath(r.get("path", "")) == target for r in rows if isinstance(r, dict)):
    raise SystemExit(f"sample file not found in query results: {rows}")
PY
  then
    pass "kora-semantic-indexer --index --force & --query ok"
  else
    fail "kora-semantic-indexer --query failed: ${qry_out:-no output}"
  fi
else
  fail "kora-semantic-indexer --index --force failed: ${idx_out:-no output}"
fi

if voice_out="$(kora-voice --status 2>&1)" && python3 - "$voice_out" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
for k in ("recording", "recorder", "whisper", "model", "available", "ttl_seconds"):
    if k not in d:
        raise SystemExit(f"missing key {k!r} in {d}")
PY
then
  pass "kora-voice --status valid JSON"
else
  fail "kora-voice --status failed: ${voice_out:-no output}"
fi

if voice_wb="$(kora-voice --waybar 2>&1)" && python3 - "$voice_wb" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
for k in ("text", "tooltip", "class"):
    if k not in d:
        raise SystemExit(f"missing key {k!r} in {d}")
if d.get("class") not in ("idle", "recording", "muted"):
    raise SystemExit(f"unexpected waybar class in {d}")
PY
then
  pass "kora-voice --waybar valid JSON"
else
  fail "kora-voice --waybar failed: ${voice_wb:-no output}"
fi

if slm_out="$(kora-slm-ctl status 2>&1)" && python3 - "$slm_out" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
for k in ("running", "ready", "binary_installed", "model_installed", "port", "idle_ttl"):
    if k not in d:
        raise SystemExit(f"missing key {k!r} in {d}")
PY
then
  pass "kora-slm-ctl status valid JSON"
else
  fail "kora-slm-ctl status failed: ${slm_out:-no output}"
fi

if models_out="$(kora-models status 2>&1)" && python3 - "$models_out" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if not isinstance(d, dict):
    raise SystemExit(f"expected dict, got {type(d).__name__}")
PY
then
  pass "kora-models status valid JSON"
else
  fail "kora-models status failed: ${models_out:-no output}"
fi

if priv_st0="$(kora-privacy status 2>&1)" && python3 - "$priv_st0" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("enabled") is not False:
    raise SystemExit(f"expected initial enabled=false, got {d}")
PY
then
  if kora-privacy enable >/dev/null 2>&1; then
    PRIVACY_DIRTY=1
    if priv_st1="$(kora-privacy status 2>&1)" && priv_wb="$(kora-privacy --waybar 2>&1)" && python3 - "$priv_st1" "$priv_wb" <<'PY'
import json, sys
st = json.loads(sys.argv[1])
wb = json.loads(sys.argv[2])
if st.get("enabled") is not True or st.get("cloud_blocked") is not True:
    raise SystemExit(f"expected enabled/cloud_blocked=true, got {st}")
if wb.get("class") != "active":
    raise SystemExit(f"expected --waybar class='active', got {wb}")
PY
    then
      if kora-privacy disable >/dev/null 2>&1; then
        PRIVACY_DIRTY=0
        if priv_st2="$(kora-privacy status 2>&1)" && python3 - "$priv_st2" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("enabled") is not False:
    raise SystemExit(f"expected enabled=false after disable, got {d}")
PY
        then
          pass "kora-privacy cycle (status -> enable -> status/--waybar -> disable -> status) ok"
        else
          fail "kora-privacy disable verification failed: ${priv_st2:-error}"
        fi
      else
        fail "kora-privacy disable failed"
      fi
    else
      fail "kora-privacy enable verification failed: ${priv_st1:-error} / ${priv_wb:-error}"
    fi
  else
    fail "kora-privacy enable failed"
  fi
else
  fail "kora-privacy initial status failed: ${priv_st0:-no output}"
fi

if mcp_out="$(kora-code-mcp --self-test 2>&1)"; then
  pass "kora-code-mcp --self-test ok"
else
  fail "kora-code-mcp --self-test failed: ${mcp_out:-no output}"
fi

# ==============================================================================
# 3. Headless Wayland + GTK4 kora-settings
# ==============================================================================
WL_RT="$(mktemp -d /tmp/kora-wl-rt-XXXXXX)"
chmod 700 "$WL_RT"
WL_CFG="$(mktemp -d /tmp/kora-wl-cfg-XXXXXX)"
mkdir -p "$WL_CFG/labwc"
if [[ -f "$HOME/.config/labwc/rc.xml" ]]; then
  cp "$HOME/.config/labwc/rc.xml" "$WL_CFG/labwc/rc.xml"
fi

WL_LOG="$WL_RT/labwc.log"
env -u WAYLAND_DISPLAY -u DISPLAY \
  XDG_RUNTIME_DIR="$WL_RT" \
  XDG_CONFIG_HOME="$WL_CFG" \
  WLR_BACKENDS=headless \
  WLR_LIBINPUT_NO_DEVICES=1 \
  WLR_RENDERER_ALLOW_SOFTWARE=1 \
  labwc >"$WL_LOG" 2>&1 &
LABWC_PID=$!

wl_sock=""
for _ in $(seq 1 50); do
  if ! kill -0 "$LABWC_PID" 2>/dev/null; then
    break
  fi
  if [[ -S "$WL_RT/wayland-0" ]]; then
    wl_sock="$WL_RT/wayland-0"
    break
  fi
  sleep 0.1
done

if [[ -n "$wl_sock" ]]; then
  pass "Headless labwc started and created $wl_sock"
else
  wl_err="$(tail -n 5 "$WL_LOG" 2>/dev/null | tr '\n' ' ' || true)"
  fail "Headless labwc failed to expose wayland-0 socket ($wl_err)"
fi

if kill -0 "$LABWC_PID" 2>/dev/null; then
  kill "$LABWC_PID" 2>/dev/null || true
  for _ in $(seq 1 20); do
    kill -0 "$LABWC_PID" 2>/dev/null || break
    sleep 0.1
  done
  kill -9 "$LABWC_PID" 2>/dev/null || true
  wait "$LABWC_PID" 2>/dev/null || true
fi
LABWC_PID=""

[[ ! -e "$HOME/kora-report.txt" ]] && REPORT_CREATED=1
if rep_out="$(kora-settings --report 2>&1)"; then
  rep_path="$(printf '%s\n' "$rep_out" | tail -n1)"
  if [[ -s "$rep_path" ]] && grep -qE '^\[(OK|WARN|BAD)\] ' "$rep_path"; then
    doc_cnt="$(grep -cE '^\[(OK|WARN|BAD)\] ' "$rep_path" || true)"
    pass "kora-settings --report generated $rep_path ($doc_cnt Kora Doctor checks)"
  else
    fail "kora-settings --report produced empty or invalid diagnostics: ${rep_out:-none}"
  fi
else
  fail "kora-settings --report failed: ${rep_out:-none}"
fi

if gtk_out="$(python3 - <<'PY' 2>&1
import ast, types
import gi
gi.require_version('Gtk', '4.0')
gi.require_version('Adw', '1')
from gi.repository import Gtk, Adw

path = '/usr/local/bin/kora-settings'
with open(path, 'r', encoding='utf-8') as fh:
    src = fh.read()
tree = ast.parse(src, filename=path)
filtered = []
for node in tree.body:
    if isinstance(node, ast.If) and '--report' in ast.unparse(node.test):
        continue
    if isinstance(node, ast.Expr) and 'Settings().run' in ast.unparse(node):
        continue
    filtered.append(node)
tree.body = filtered
mod = types.ModuleType('kora_settings')
mod.__file__ = path
exec(compile(tree, path, 'exec'), mod.__dict__)

assert hasattr(mod, 'Settings') and issubclass(mod.Settings, Adw.Application), 'Settings missing'
assert callable(getattr(mod.Settings, 'p_ru', None)), 'Settings.p_ru missing'
assert callable(getattr(mod.Settings, 'p_ai', None)), 'Settings.p_ai missing'
assert callable(getattr(mod, 'checks', None)), 'checks() missing'
print(f"Gtk={Gtk.get_major_version()}.{Gtk.get_minor_version()} Adw={Adw.get_major_version()}.{Adw.get_minor_version()} Settings.p_ru+p_ai+checks OK")
PY
)"; then
  pass "Python GTK4/Libadwaita + kora-settings module load: $gtk_out"
else
  fail "Python GTK4/Libadwaita / kora-settings load failed: $gtk_out"
fi

if code_chk="$(kora-code --check --require-gi 2>&1)"; then
  pass "kora-code --check --require-gi GTK4 load ok: ${code_chk:-ok}"
else
  fail "kora-code --check --require-gi failed: ${code_chk:-error}"
fi

# ==============================================================================
# 4. RU Ecosystem Module real Linux E2E (pcscd.socket + udev + dock.json)
# ==============================================================================
DOCK_JSON="$HOME/.config/waybar/dock.json"
UDEV_RULE="/etc/udev/rules.d/99-kora-crypto-tokens.rules"

ru_init_ok=1
if ! ru_st0="$(HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-ru-module status 2>&1)" || ! python3 - "$ru_st0" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("enabled") is not False:
    raise SystemExit(f"expected enabled=false, got {d}")
PY
then
  fail "RU module initial status expected enabled=false, got: ${ru_st0:-error}"
  ru_init_ok=0
fi

pcscd_init="$(systemctl is-active pcscd.socket 2>/dev/null || true)"
if [[ "$pcscd_init" == "active" ]]; then
  fail "Initial pcscd.socket is active (expected inactive)"
  ru_init_ok=0
fi

if [[ -e "$UDEV_RULE" || -L "$UDEV_RULE" ]]; then
  fail "Initial $UDEV_RULE exists (expected absent)"
  ru_init_ok=0
fi

if [[ ! -f "$DOCK_JSON" ]] || ! check_dock_gosuslugi "$DOCK_JSON" absent >/dev/null 2>&1; then
  fail "Initial $DOCK_JSON missing or already contains image#gosuslugi"
  ru_init_ok=0
fi

if [[ "$ru_init_ok" -eq 1 ]]; then
  pass "RU module initial state clean (disabled, pcscd inactive, udev absent, dock clean)"
fi

if ru_en_out="$(HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-ru-module enable 2>&1)"; then
  RU_MOD_DIRTY=1
  ru_en_ok=1

  if ! ru_st1="$(HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-ru-module status 2>&1)" || ! python3 - "$ru_st1" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("enabled") is not True:
    raise SystemExit(f"expected enabled=true, got {d}")
PY
  then
    fail "RU module enable: status enabled != true (${ru_st1:-error})"
    ru_en_ok=0
  fi

  pcscd_on="$(systemctl is-active pcscd.socket 2>/dev/null || true)"
  if [[ "$pcscd_on" != "active" ]]; then
    fail "RU module enable: pcscd.socket is '$pcscd_on' (expected active)"
    ru_en_ok=0
  fi

  if [[ ! -L "$UDEV_RULE" || ! -e "$UDEV_RULE" ]]; then
    fail "RU module enable: valid symlink $UDEV_RULE missing"
    ru_en_ok=0
  fi

  if ! dock_err="$(check_dock_gosuslugi "$DOCK_JSON" present 2>&1)"; then
    fail "RU module enable: dock.json check failed ($dock_err)"
    ru_en_ok=0
  fi

  if ! doc_json="$(HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-ru-module doctor-json 2>&1)" || ! python3 - "$doc_json" <<'PY'
import json, sys
items = json.loads(sys.argv[1])
if not isinstance(items, list) or not items:
    raise SystemExit(f"expected non-empty list, got {items!r}")
for it in items:
    if it.get("status") not in ("ok", "warn", "bad") or "title" not in it:
        raise SystemExit(f"invalid doctor-json item: {it!r}")
PY
  then
    fail "RU module enable: doctor-json invalid (${doc_json:-error})"
    ru_en_ok=0
  fi

  if [[ "$ru_en_ok" -eq 1 ]]; then
    pass "RU module ENABLE ok (enabled=true, pcscd.socket active, udev symlink + dock.json + doctor-json valid)"
  fi
else
  fail "kora-ru-module enable failed: ${ru_en_out:-non-zero exit}"
fi

if ru_dis_out="$(HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-ru-module disable 2>&1)"; then
  RU_MOD_DIRTY=0
  ru_dis_ok=1

  if ! ru_st2="$(HOME="$HOME" XDG_CONFIG_HOME="$HOME/.config" kora-ru-module status 2>&1)" || ! python3 - "$ru_st2" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("enabled") is not False:
    raise SystemExit(f"expected enabled=false, got {d}")
PY
  then
    fail "RU module disable: status enabled != false (${ru_st2:-error})"
    ru_dis_ok=0
  fi

  pcscd_off="$(systemctl is-active pcscd.socket 2>/dev/null || true)"
  if [[ "$pcscd_off" == "active" ]]; then
    fail "RU module disable: pcscd.socket still active"
    ru_dis_ok=0
  fi

  if [[ -e "$UDEV_RULE" || -L "$UDEV_RULE" ]]; then
    fail "RU module disable: $UDEV_RULE still present"
    ru_dis_ok=0
  fi

  if ! dock_err="$(check_dock_gosuslugi "$DOCK_JSON" absent 2>&1)"; then
    fail "RU module disable: dock.json check failed ($dock_err)"
    ru_dis_ok=0
  fi

  if [[ "$ru_dis_ok" -eq 1 ]]; then
    pass "RU module DISABLE ok (enabled=false, pcscd.socket inactive, udev + dock.json clean)"
  fi
else
  fail "kora-ru-module disable failed: ${ru_dis_out:-non-zero exit}"
fi

# ==============================================================================
# 5. Repository verification suite (verify_all.py -> 12/12)
# ==============================================================================
if [[ -f "$VERIFY_ALL" ]]; then
  if verify_out="$(python3 "$VERIFY_ALL" 2>&1)" && grep -q 'Summary: 12 passed, 0 failed' <<<"$verify_out"; then
    pass "verify_all.py: 12/12 passed"
  else
    fail "verify_all.py did not pass 12/12:"
    printf '%s\n' "$verify_out" | sed 's/^/  /'
  fi
else
  fail "verify_all.py not found at $VERIFY_ALL"
fi

# ==============================================================================
# Metrics Summary
# ==============================================================================
swarm_rss_total_mb="$(awk -v kb="$SWARM_RSS_TOTAL_KB" 'BEGIN {printf "%.1f", kb/1024}')"
printf '\n=== Kora OS VM Verification Metrics ===\n'
printf 'Kernel      : %s\n' "$KVER"
printf 'Memory      : %s\n' "$MEM_SUMMARY"
printf 'Sysctl VM   : %s\n' "$SYSCTL_SUMMARY"
printf 'Zram        : %s\n' "$ZRAM_SUMMARY"
printf 'Cgroups v2  : kora-agents.slice %s\n' "$SLICE_SUMMARY"
printf 'AI Swarm RSS: %s KB (%s MB total)\n' "$SWARM_RSS_TOTAL_KB" "$swarm_rss_total_mb"
if [[ ${#DAEMON_METRICS[@]} -gt 0 ]]; then
  for m in "${DAEMON_METRICS[@]}"; do
    printf '  - %s\n' "$m"
  done
fi
printf 'Results     : PASS=%d WARN=%d FAIL=%d\n' "$PASS_COUNT" "$WARN_COUNT" "$FAIL_COUNT"

if [[ "$FAIL_COUNT" -gt 0 ]]; then
  exit 1
fi
exit 0
