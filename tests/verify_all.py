#!/usr/bin/env python3
"""Full static and smoke-test verification suite for Kora OS v0.5.0."""
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
OVERLAY_DIR = BUILD_DIR / "overlay"
BIN_DIR = OVERLAY_DIR / "usr" / "local" / "bin"
USER_SYSTEMD_DIR = OVERLAY_DIR / "etc" / "systemd" / "user"


class CheckFailure(Exception):
    pass


def _first_line(path: Path) -> str:
    try:
        with path.open("rb") as f:
            return f.readline(256).decode("utf-8", errors="ignore").strip()
    except OSError:
        return ""


def discover_targets():
    shell_files = []
    python_files = []
    json_files = []

    install_sh = ROOT / "install.sh"
    if install_sh.is_file():
        shell_files.append(install_sh)

    for dirpath, dirnames, filenames in os.walk(BUILD_DIR):
        dirnames[:] = [d for d in sorted(dirnames) if d not in ("__pycache__", ".git")]
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix == ".json":
                json_files.append(p)
                continue
            line0 = _first_line(p)
            if p.suffix == ".py" or (line0.startswith("#!") and "python" in line0):
                python_files.append(p)
            elif p.suffix == ".sh" or (line0.startswith("#!") and re.search(r"\b(?:ba)?sh\b", line0)):
                shell_files.append(p)

    return shell_files, python_files, json_files


def check_shell_syntax(shell_files):
    failures = []
    for p in shell_files:
        res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        if res.returncode != 0:
            failures.append(f"{p.relative_to(ROOT)}: {res.stderr.strip() or res.stdout.strip()}")
    if failures:
        raise CheckFailure("bash -n failures:\n  " + "\n  ".join(failures))
    return f"{len(shell_files)} shell scripts passed bash -n"


def check_python_syntax(python_files):
    failures = []
    with tempfile.TemporaryDirectory(prefix="kora_pyc_", dir="/tmp") as pyc_dir:
        env = {**os.environ, "PYTHONPYCACHEPREFIX": pyc_dir}
        for p in python_files:
            res = subprocess.run([sys.executable, "-m", "py_compile", str(p)],
                                 capture_output=True, text=True, env=env)
            if res.returncode != 0:
                failures.append(f"{p.relative_to(ROOT)}: {res.stderr.strip() or res.stdout.strip()}")
    if failures:
        raise CheckFailure("py_compile failures:\n  " + "\n  ".join(failures))
    return f"{len(python_files)} Python files passed py_compile"


def check_json_files(json_files):
    failures = []
    for p in json_files:
        try:
            with p.open("r", encoding="utf-8") as f:
                json.load(f)
        except Exception as exc:
            failures.append(f"{p.relative_to(ROOT)}: {exc}")
    if failures:
        raise CheckFailure("JSON parse failures:\n  " + "\n  ".join(failures))

    dock_path = OVERLAY_DIR / "etc" / "skel" / ".config" / "waybar" / "dock.json"
    if not dock_path.is_file():
        raise CheckFailure(f"Missing {dock_path.relative_to(ROOT)}")
    dock = json.loads(dock_path.read_text(encoding="utf-8"))
    if "image#gosuslugi" in dock or "image#gosuslugi" in dock.get("modules-center", []):
        raise CheckFailure("waybar/dock.json must NOT contain image#gosuslugi by default")

    top_path = OVERLAY_DIR / "etc" / "skel" / ".config" / "waybar" / "top.json"
    if not top_path.is_file():
        raise CheckFailure(f"Missing {top_path.relative_to(ROOT)}")
    top = json.loads(top_path.read_text(encoding="utf-8"))
    if "custom/ai" not in top:
        raise CheckFailure("waybar/top.json missing custom/ai module")

    return f"{len(json_files)} JSON files valid; waybar top.json/dock.json defaults verified"


def check_xml_and_svg():
    xml_targets = [
        OVERLAY_DIR / "etc" / "skel" / ".config" / "labwc" / "rc.xml",
        OVERLAY_DIR / "usr" / "share" / "kora" / "icons" / "gosuslugi.svg",
    ]
    missing = [str(p.relative_to(ROOT)) for p in xml_targets if not p.is_file()]
    if missing:
        raise CheckFailure("Missing XML/SVG files: " + ", ".join(missing))
    for p in xml_targets:
        ET.parse(p)
    return f"{len(xml_targets)} XML/SVG files valid"


def check_systemd_execstart():
    if not USER_SYSTEMD_DIR.is_dir():
        raise CheckFailure(f"Missing directory: {USER_SYSTEMD_DIR.relative_to(ROOT)}")

    services = sorted(USER_SYSTEMD_DIR.glob("*.service"))
    if not services:
        raise CheckFailure(f"No .service files found in {USER_SYSTEMD_DIR.relative_to(ROOT)}")

    expected_services = {
        "kora-agentd.service",
        "kora-oom-guard.service",
        "kora-doctor-daemon.service",
        "kora-semantic.service",
        "kora-slm.service",
    }
    found_names = {s.name for s in services}
    missing = sorted(expected_services - found_names)
    if missing:
        raise CheckFailure("Missing expected user systemd services: " + ", ".join(missing))

    slice_file = USER_SYSTEMD_DIR / "kora-agents.slice"
    if not slice_file.is_file():
        raise CheckFailure("Missing build/overlay/etc/systemd/user/kora-agents.slice")

    checked = 0
    for svc in services:
        content = svc.read_text(encoding="utf-8")
        exec_lines = [ln.split("=", 1)[1].strip() for ln in content.splitlines() if ln.strip().startswith("ExecStart=")]
        if not exec_lines:
            raise CheckFailure(f"{svc.name}: missing ExecStart=")
        for raw_cmd in exec_lines:
            cmd = raw_cmd.lstrip("-@!+ ")
            parts = shlex.split(cmd)
            if not parts:
                raise CheckFailure(f"{svc.name}: empty ExecStart")
            exe = parts[0]
            if not exe.startswith("/usr/local/bin/"):
                raise CheckFailure(f"{svc.name}: ExecStart target {exe!r} is not under /usr/local/bin/")
            rel_bin = OVERLAY_DIR / exe.lstrip("/")
            if not rel_bin.is_file():
                raise CheckFailure(f"{svc.name}: ExecStart target missing in overlay: {rel_bin.relative_to(ROOT)}")
            if not os.access(rel_bin, os.X_OK):
                raise CheckFailure(f"{svc.name}: ExecStart target is not executable (+x): {rel_bin.relative_to(ROOT)}")
            checked += 1

    # Also ensure every file in overlay /usr/local/bin is executable
    non_exec = [
        str(p.relative_to(ROOT))
        for p in sorted(BIN_DIR.iterdir())
        if p.is_file() and not os.access(p, os.X_OK)
    ]
    if non_exec:
        raise CheckFailure("Non-executable files in overlay /usr/local/bin: " + ", ".join(non_exec))

    return f"{len(services)} services ({checked} ExecStart targets) and all /usr/local/bin files executable"


def _rpc_call(sock_path: Path, payload: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
    line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
    if not line:
        raise CheckFailure(f"Empty RPC response for {payload}")
    return json.loads(line)


def smoke_test_agentd():
    agentd = BIN_DIR / "kora-agentd"
    if not agentd.is_file():
        raise CheckFailure("Missing kora-agentd")

    with tempfile.TemporaryDirectory(prefix="kora_ag_", dir="/tmp") as tmpdir:
        tmp = Path(tmpdir)
        sock_path = tmp / "agent.sock"
        mock_bin = tmp / "bin"
        mock_bin.mkdir()
        log_file = tmp / "invoked.log"
        # Provide stub tools so Tier 0 intents don't fail or launch GUI apps during tests
        for tool in ("kora-nightlight", "kora-theme", "kora-settings", "kora-ru-module", "kora-gosuslugi"):
            stub = mock_bin / tool
            stub.write_text(f"#!/bin/sh\necho \"{tool} $*\" >> \"{log_file}\"\nexit 0\n", encoding="utf-8")
            stub.chmod(0o755)

        env = {
            **os.environ,
            "PATH": f"{mock_bin}:{os.environ.get('PATH', '')}",
            "XDG_RUNTIME_DIR": str(tmp),
            "HOME": str(tmp),
        }
        proc = subprocess.Popen(
            [sys.executable, str(agentd), "--socket", str(sock_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=1)
                    raise CheckFailure(f"kora-agentd exited early ({proc.returncode}): {err or out}")
                if sock_path.exists():
                    try:
                        st_resp = _rpc_call(sock_path, {"cmd": "status"})
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        pass
                time.sleep(0.05)
            else:
                raise CheckFailure("Timed out waiting for kora-agentd socket")

            if not st_resp.get("ok"):
                raise CheckFailure(f"kora-agentd status not ok: {st_resp}")

            intent_resp = _rpc_call(sock_path, {"cmd": "intent", "query": "включи ночной режим"})
            if not intent_resp.get("ok") or intent_resp.get("action") != "nightlight_on":
                raise CheckFailure(f"kora-agentd Tier 0 intent failed: {intent_resp}")
            if not log_file.is_file() or "kora-nightlight" not in log_file.read_text(encoding="utf-8"):
                raise CheckFailure("kora-agentd Tier 0 intent did not invoke kora-nightlight")

            # Verify --status Waybar output exits 0 and emits valid active JSON
            wb = subprocess.run(
                [sys.executable, str(agentd), "--status", "--socket", str(sock_path)],
                capture_output=True, text=True, env=env, timeout=5
            )
            if wb.returncode != 0:
                raise CheckFailure(f"kora-agentd --status failed ({wb.returncode}): {wb.stderr}")
            wb_json = json.loads(wb.stdout.strip())
            for k in ("text", "tooltip", "class"):
                if k not in wb_json:
                    raise CheckFailure(f"kora-agentd --status missing key {k!r}: {wb_json}")
            if wb_json.get("class") != "active":
                raise CheckFailure(f"kora-agentd --status expected class='active', got {wb_json}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    return f"kora-agentd socket status + Tier 0 intent + --status Waybar JSON ok"


def smoke_test_ru_module():
    ru_mod = BIN_DIR / "kora-ru-module"
    if not ru_mod.is_file():
        raise CheckFailure("Missing kora-ru-module")

    dock_src = OVERLAY_DIR / "etc" / "skel" / ".config" / "waybar" / "dock.json"
    rules_src = OVERLAY_DIR / "usr" / "share" / "kora" / "ru-module" / "99-kora-crypto-tokens.rules"
    if not rules_src.is_file():
        raise CheckFailure("Missing 99-kora-crypto-tokens.rules")

    with tempfile.TemporaryDirectory(prefix="kora_ru_", dir="/tmp") as tmpdir:
        root = Path(tmpdir)
        waybar_dir = root / ".config" / "waybar"
        waybar_dir.mkdir(parents=True)
        dock_dst = waybar_dir / "dock.json"
        shutil.copy2(dock_src, dock_dst)

        rules_target_dir = root / "usr" / "share" / "kora" / "ru-module"
        rules_target_dir.mkdir(parents=True)
        shutil.copy2(rules_src, rules_target_dir / rules_src.name)
        (root / "etc" / "udev" / "rules.d").mkdir(parents=True)
        (root / "usr" / "local" / "share" / "ca-certificates" / "gosuslugi").mkdir(parents=True)

        env = {
            **os.environ,
            "KORA_TEST_ROOT": str(root),
            "HOME": str(root),
        }

        def run_ru(*args):
            res = subprocess.run([sys.executable, str(ru_mod), *args],
                                 capture_output=True, text=True, env=env, timeout=10)
            if res.returncode != 0:
                raise CheckFailure(f"kora-ru-module {' '.join(args)} failed ({res.returncode}): {res.stderr or res.stdout}")
            return res.stdout.strip()

        # 1. Initial status -> enabled=False
        st0 = json.loads(run_ru("status"))
        if st0.get("enabled") is not False:
            raise CheckFailure(f"Expected initial enabled=False, got {st0}")
        for key in ("enabled", "pcscd", "certs", "token", "cryptopro", "chromium_gost"):
            if key not in st0:
                raise CheckFailure(f"status JSON missing key {key!r}: {st0}")

        # 2. Enable -> enabled=True + image#gosuslugi added to dock.json
        run_ru("enable")
        st1 = json.loads(run_ru("status"))
        if st1.get("enabled") is not True:
            raise CheckFailure(f"Expected enabled=True after enable, got {st1}")

        dock_on = json.loads(dock_dst.read_text(encoding="utf-8"))
        mc = dock_on.get("modules-center", [])
        if "image#gosuslugi" not in mc or "image#gosuslugi" not in dock_on:
            raise CheckFailure(f"image#gosuslugi not added to dock.json on enable: {dock_on}")
        if "image#settings" in mc and mc.index("image#gosuslugi") > mc.index("image#settings"):
            raise CheckFailure(f"image#gosuslugi should appear before image#settings: {mc}")

        # Idempotent re-enable check
        run_ru("enable")
        dock_on2 = json.loads(dock_dst.read_text(encoding="utf-8"))
        if dock_on2.get("modules-center", []).count("image#gosuslugi") != 1:
            raise CheckFailure(f"enable is not idempotent on dock.json: {dock_on2.get('modules-center')}")

        # 3. doctor-json schema check
        doc_items = json.loads(run_ru("doctor-json"))
        if not isinstance(doc_items, list) or not doc_items:
            raise CheckFailure(f"doctor-json expected non-empty list, got {doc_items}")
        for item in doc_items:
            if item.get("status") not in ("ok", "warn", "bad"):
                raise CheckFailure(f"doctor-json invalid status in {item}")
            for req in ("title", "detail", "fix_label", "fix_cmd"):
                if req not in item:
                    raise CheckFailure(f"doctor-json item missing {req!r}: {item}")

        # 4. Disable -> enabled=False + image#gosuslugi removed from dock.json
        run_ru("disable")
        st2 = json.loads(run_ru("status"))
        if st2.get("enabled") is not False:
            raise CheckFailure(f"Expected enabled=False after disable, got {st2}")

        dock_off = json.loads(dock_dst.read_text(encoding="utf-8"))
        if "image#gosuslugi" in dock_off.get("modules-center", []) or "image#gosuslugi" in dock_off:
            raise CheckFailure(f"image#gosuslugi not removed from dock.json on disable: {dock_off}")

    return "kora-ru-module lifecycle (status/enable/doctor-json/disable + dock.json) ok"


def _run_tool(bin_path: Path, args: list[str], env: dict[str, str], check_rc: bool = True, timeout: int = 10):
    res = subprocess.run([sys.executable, str(bin_path), *args], capture_output=True, text=True, env=env, timeout=timeout)
    if check_rc and res.returncode != 0:
        raise CheckFailure(f"{bin_path.name} {' '.join(args)} failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
    return res


def smoke_test_privacy():
    priv = BIN_DIR / "kora-privacy"
    if not priv.is_file():
        raise CheckFailure("Missing kora-privacy")

    with tempfile.TemporaryDirectory(prefix="kora_priv_", dir="/tmp") as tmpdir:
        root = Path(tmpdir)
        tmp_cache = root / ".cache" / "kora" / "tmp"
        tmp_cache.mkdir(parents=True)
        junk = tmp_cache / "junk.tmp"
        junk.write_text("secret", encoding="utf-8")

        env = {**os.environ, "KORA_TEST_ROOT": str(root), "HOME": str(root)}

        st0 = json.loads(_run_tool(priv, ["status"], env).stdout.strip())
        for key in ("enabled", "mic_muted", "cloud_blocked", "cache_clean"):
            if key not in st0:
                raise CheckFailure(f"kora-privacy status missing {key!r}: {st0}")
        if st0.get("enabled") is not False or st0.get("cloud_blocked") is not False:
            raise CheckFailure(f"Expected initial privacy disabled: {st0}")

        wb0 = json.loads(_run_tool(priv, ["--waybar"], env).stdout.strip())
        for key in ("text", "tooltip", "class"):
            if key not in wb0:
                raise CheckFailure(f"kora-privacy --waybar missing {key!r}: {wb0}")
        if wb0.get("class") != "inactive":
            raise CheckFailure(f"Expected initial --waybar class='inactive', got {wb0}")

        _run_tool(priv, ["enable"], env)
        if not (root / ".config" / "kora" / "privacy.enabled").is_file():
            raise CheckFailure("privacy.enabled flag not created on enable")
        if junk.exists():
            raise CheckFailure("kora-privacy enable did not purge ~/.cache/kora/tmp")

        st1 = json.loads(_run_tool(priv, ["status"], env).stdout.strip())
        if st1.get("enabled") is not True or st1.get("cloud_blocked") is not True or st1.get("cache_clean") is not True:
            raise CheckFailure(f"Expected privacy enabled/blocked/clean after enable, got {st1}")

        wb1 = json.loads(_run_tool(priv, ["--waybar"], env).stdout.strip())
        if wb1.get("class") != "active" or not wb1.get("text"):
            raise CheckFailure(f"Expected active --waybar with icon text, got {wb1}")

        _run_tool(priv, ["disable"], env)
        if (root / ".config" / "kora" / "privacy.enabled").exists():
            raise CheckFailure("privacy.enabled flag still exists after disable")
        st2 = json.loads(_run_tool(priv, ["status"], env).stdout.strip())
        if st2.get("enabled") is not False or st2.get("cloud_blocked") is not False:
            raise CheckFailure(f"Expected privacy disabled after disable, got {st2}")

        _run_tool(priv, ["toggle"], env)
        if json.loads(_run_tool(priv, ["status"], env).stdout.strip()).get("enabled") is not True:
            raise CheckFailure("kora-privacy toggle did not enable")
        _run_tool(priv, ["toggle"], env)
        if json.loads(_run_tool(priv, ["status"], env).stdout.strip()).get("enabled") is not False:
            raise CheckFailure("kora-privacy toggle did not disable")

    return "kora-privacy lifecycle (status/enable/disable/toggle + --waybar + cache purge) ok"


def smoke_test_models_and_slm():
    cat_path = OVERLAY_DIR / "usr" / "share" / "kora" / "models" / "catalog.json"
    if not cat_path.is_file():
        raise CheckFailure(f"Missing {cat_path.relative_to(ROOT)}")
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    if not isinstance(catalog, list) or len(catalog) < 4:
        raise CheckFailure(f"catalog.json expected list of >=4 models, got {type(catalog).__name__}")
    expected_ids = {"qwen2.5-0.5b-q4", "qwen2.5-coder-0.5b-q4", "whisper-tiny-q4", "bge-micro-v2-onnx"}
    found_ids = {m.get("id") for m in catalog if isinstance(m, dict)}
    missing_ids = sorted(expected_ids - found_ids)
    if missing_ids:
        raise CheckFailure(f"catalog.json missing model ids: {', '.join(missing_ids)}")
    for item in catalog:
        for req in ("id", "name", "kind", "filename", "url", "size_mb", "sha256"):
            if req not in item:
                raise CheckFailure(f"catalog.json model {item.get('id')} missing {req!r}")

    models_bin = BIN_DIR / "kora-models"
    slm_bin = BIN_DIR / "kora-slm-ctl"
    for b in (models_bin, slm_bin):
        if not b.is_file():
            raise CheckFailure(f"Missing {b.relative_to(ROOT)}")

    with tempfile.TemporaryDirectory(prefix="kora_models_", dir="/tmp") as tmpdir:
        root = Path(tmpdir)
        cat_dst = root / "usr" / "share" / "kora" / "models" / "catalog.json"
        cat_dst.parent.mkdir(parents=True)
        shutil.copy2(cat_path, cat_dst)

        env = {
            **os.environ,
            "KORA_TEST_ROOT": str(root),
            "HOME": str(root),
            "KORA_SLM_MODEL": str(root / "nonexistent.gguf"),
            "KORA_LLAMA_SERVER": str(root / "nonexistent-llama-server"),
        }

        lst = json.loads(_run_tool(models_bin, ["list"], env).stdout.strip())
        if not isinstance(lst, list) or len(lst) < 4 or not all("installed" in m for m in lst):
            raise CheckFailure(f"kora-models list unexpected output: {lst}")

        st = json.loads(_run_tool(models_bin, ["status"], env).stdout.strip())
        if not isinstance(st, dict):
            raise CheckFailure(f"kora-models status unexpected output: {st}")

        _run_tool(models_bin, ["config", "--tier2-url", "http://127.0.0.1:9", "--tier2-model", "test-t2", "--ttl", "45"], env)
        cfg_file = root / ".config" / "kora" / "ai-models.json"
        if not cfg_file.is_file():
            raise CheckFailure("kora-models config did not create ai-models.json in KORA_TEST_ROOT")

        slm_st = json.loads(_run_tool(slm_bin, ["status"], env).stdout.strip())
        for req in ("running", "ready", "binary_installed", "model_installed", "port", "idle_ttl"):
            if req not in slm_st:
                raise CheckFailure(f"kora-slm-ctl status missing {req!r}: {slm_st}")

        priv_flag = root / ".config" / "kora" / "privacy.enabled"
        priv_flag.parent.mkdir(parents=True, exist_ok=True)
        priv_flag.write_text("1\n", encoding="utf-8")

        q_res = _run_tool(slm_bin, ["query", "hello"], env, check_rc=False)
        if q_res.returncode == 0:
            raise CheckFailure(f"kora-slm-ctl query unexpectedly succeeded under privacy.enabled: {q_res.stdout}")
        try:
            q_json = json.loads(q_res.stdout.strip())
        except Exception as exc:
            raise CheckFailure(f"kora-slm-ctl query privacy error not valid JSON: {q_res.stdout!r} ({exc})")
        if q_json.get("error") != "privacy_blocked" or q_json.get("cloud_blocked") is not True:
            raise CheckFailure(f"kora-slm-ctl expected error='privacy_blocked' and cloud_blocked=True, got {q_json}")

        qt_res = _run_tool(slm_bin, ["query", "--text", "hello"], env, check_rc=False)
        combined = f"{qt_res.stdout}\n{qt_res.stderr}".lower()
        if qt_res.returncode == 0 or "privacy" not in combined:
            raise CheckFailure(f"kora-slm-ctl query --text did not block under privacy.enabled: rc={qt_res.returncode} out={combined.strip()}")

    return "catalog.json (4 models) + kora-models (list/status/config) + kora-slm-ctl privacy block ok"


def smoke_test_kora_code():
    mcp = BIN_DIR / "kora-code-mcp"
    code = BIN_DIR / "kora-code"
    settings = BIN_DIR / "kora-settings"
    svg = OVERLAY_DIR / "usr" / "share" / "kora" / "icons" / "code.svg"
    desktop = OVERLAY_DIR / "usr" / "share" / "applications" / "kora-code.desktop"
    for p in (mcp, code, settings, svg, desktop):
        if not p.is_file():
            raise CheckFailure(f"Missing {p.relative_to(ROOT)}")

    ET.parse(svg)
    desk_txt = desktop.read_text(encoding="utf-8")
    for token in ("[Desktop Entry]", "Exec=kora-code", "Icon=/usr/share/kora/icons/code.svg", "Categories=Development;TextEditor;"):
        if token not in desk_txt:
            raise CheckFailure(f"kora-code.desktop missing {token!r}")

    _run_tool(mcp, ["--self-test"], dict(os.environ), timeout=15)
    _run_tool(code, ["--check"], dict(os.environ), timeout=15)

    settings_src = settings.read_text(encoding="utf-8")
    for marker in ("def p_ai(", "ИИ и Приватность", "kora-privacy", "kora-models"):
        if marker not in settings_src:
            raise CheckFailure(f"kora-settings missing {marker!r}")

    return "kora-code-mcp --self-test + kora-code --check + code.svg + kora-code.desktop + Settings.p_ai ok"


def smoke_test_voice():
    voice = BIN_DIR / "kora-voice"
    if not voice.is_file():
        raise CheckFailure("Missing kora-voice")

    with tempfile.TemporaryDirectory(prefix="kora_voice_", dir="/tmp") as tmpdir:
        root = Path(tmpdir)
        env = {**os.environ, "KORA_TEST_ROOT": str(root), "HOME": str(root), "XDG_RUNTIME_DIR": str(root / "rt")}

        st = json.loads(_run_tool(voice, ["--status"], env).stdout.strip())
        for req in ("recording", "recorder", "whisper", "model", "available", "ttl_seconds"):
            if req not in st:
                raise CheckFailure(f"kora-voice --status missing {req!r}: {st}")

        _run_tool(voice, ["--set-lang", "ru"], env)
        wb0 = json.loads(_run_tool(voice, ["--waybar"], env).stdout.strip())
        for req in ("text", "tooltip", "class"):
            if req not in wb0:
                raise CheckFailure(f"kora-voice --waybar missing {req!r}: {wb0}")
        if wb0.get("class") not in ("idle", "recording"):
            raise CheckFailure(f"Expected idle/recording class without privacy, got {wb0}")

        priv_flag = root / ".config" / "kora" / "privacy.enabled"
        priv_flag.parent.mkdir(parents=True, exist_ok=True)
        priv_flag.write_text("1\n", encoding="utf-8")

        wb1 = json.loads(_run_tool(voice, ["--waybar"], env).stdout.strip())
        if wb1.get("class") != "muted":
            raise CheckFailure(f"Expected kora-voice --waybar class='muted' under privacy.enabled, got {wb1}")

        _run_tool(voice, ["--toggle"], env, check_rc=False)
        st_after = json.loads(_run_tool(voice, ["--status"], env).stdout.strip())
        if st_after.get("recording") is not False:
            raise CheckFailure(f"kora-voice --toggle started recording while privacy enabled: {st_after}")

    top = json.loads((OVERLAY_DIR / "etc" / "skel" / ".config" / "waybar" / "top.json").read_text(encoding="utf-8"))
    for mod in ("custom/ai", "custom/voice", "custom/privacy"):
        if mod not in top:
            raise CheckFailure(f"waybar/top.json missing {mod!r}")
    css = (OVERLAY_DIR / "etc" / "skel" / ".config" / "waybar" / "style.css").read_text(encoding="utf-8")
    for sel in ("#custom-voice", "#custom-privacy"):
        if sel not in css:
            raise CheckFailure(f"waybar/style.css missing {sel!r}")

    return "kora-voice --status/--set-lang/--waybar + privacy mute + waybar top.json/style.css ok"


def check_arm64_and_v05_build():
    kbuild = (BUILD_DIR / "kora-build.sh").read_text(encoding="utf-8")
    mkiso = (BUILD_DIR / "mkiso.sh").read_text(encoding="utf-8")
    wf = (ROOT / ".github" / "workflows" / "build-iso.yml").read_text(encoding="utf-8")
    inst = (ROOT / "install.sh").read_text(encoding="utf-8")

    for tok in ("KORA_VERSION:-0.5.0", "KORA_ARCH", "arm64", "ports.ubuntu.com/ubuntu-ports", "grub-efi-arm64-bin"):
        if tok not in kbuild:
            raise CheckFailure(f"build/kora-build.sh missing {tok!r}")
    for tok in ("KORA_VERSION:-0.5.0", "KORA_ARCH", "arm64-efi", "BOOTAA64.EFI"):
        if tok not in mkiso:
            raise CheckFailure(f"build/mkiso.sh missing {tok!r}")
    for tok in ("arm64", "KORA_ARCH"):
        if tok not in wf:
            raise CheckFailure(f".github/workflows/build-iso.yml missing {tok!r}")
    for tok in ("models", "kora-code.desktop"):
        if tok not in inst:
            raise CheckFailure(f"install.sh missing {tok!r}")

    return "v0.5.0 default version + amd64/arm64 support in build scripts, workflow, install.sh ok"


def smoke_test_kora_cheetah():
    cheetah_src = ROOT / "src" / "kora-cheetah"
    slm_bin = BIN_DIR / "kora-slm-ctl"
    if not (cheetah_src / "Makefile").is_file():
        raise CheckFailure("Missing src/kora-cheetah/Makefile")

    with tempfile.TemporaryDirectory(prefix="kora_cheetah_", dir="/tmp") as tmpdir:
        tmp = Path(tmpdir)
        bin_out = tmp / "kora-cheetah"
        src_files = [
            str(cheetah_src / "src" / f)
            for f in (
                "kernels.c",
                "pager.c",
                "zero_impact.c",
                "tokenizer.c",
                "transformer.c",
                "safetensors.c",
                "engine.c",
                "server.c",
                "main.c",
            )
        ]
        extra_srcs = [str(cheetah_src / "src" / "metal_backend.m")] if sys.platform == "darwin" else []
        extra_ldflags = ["-framework", "Metal", "-framework", "Foundation"] if sys.platform == "darwin" else []
        comp = subprocess.run(
            ["cc", "-O2", "-std=c11", f"-I{cheetah_src / 'include'}", "-pthread", *src_files, *extra_srcs, "-o", str(bin_out), "-lm", *extra_ldflags],
            capture_output=True, text=True, timeout=20,
        )
        if comp.returncode != 0:
            raise CheckFailure(f"kora-cheetah C build failed: {comp.stderr}")

        st_res = subprocess.run([str(bin_out), "--self-test"], capture_output=True, text=True, timeout=10)
        if st_res.returncode != 0:
            raise CheckFailure(f"kora-cheetah --self-test failed: {st_res.stderr or st_res.stdout}")
        st_json = json.loads(st_res.stdout.strip())
        for req_flag in ("ok", "q4_0", "q4_0_nt", "b158_lut", "bpe", "kora4_4k_aligned", "qwen2_moe_gqa", "kv_q8_ram_arena"):
            if not st_json.get(req_flag):
                raise CheckFailure(f"kora-cheetah --self-test missing/false {req_flag!r}: {st_json}")
        if st_json.get("moe_topk") != [19, 47]:
            raise CheckFailure(f"Unexpected kora-cheetah moe_topk: {st_json}")

        # Build minimal safetensors shard + config.json, convert to 4KB-aligned .kora4, and run E2E Tier 1 query via kora-slm-ctl
        hdr = b'{"embed.weight":{"dtype":"F32","shape":[1,32],"data_offsets":[0,128]}}'
        shard_path = tmp / "shard1.safetensors"
        shard_path.write_bytes(len(hdr).to_bytes(8, "little") + hdr + (b"\x00" * 128))
        (tmp / "config.json").write_text(
            '{"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":1}',
            encoding="utf-8",
        )
        tok_vocab = {f"t{i}": i for i in range(1100)}
        (tmp / "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": tok_vocab, "merges": ["t0 t1"]}}),
            encoding="utf-8",
        )
        kora4_out = tmp / "converted.kora4"
        conv = subprocess.run(
            [str(bin_out), "convert", str(shard_path), "-o", str(kora4_out)],
            capture_output=True, text=True, timeout=10,
        )
        if conv.returncode != 0 or not kora4_out.is_file():
            raise CheckFailure(f"kora-cheetah convert failed: {conv.stderr or conv.stdout}")

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]

        env = {
            **os.environ,
            "KORA_TEST_ROOT": str(tmp),
            "HOME": str(tmp),
            "XDG_RUNTIME_DIR": str(tmp),
            "KORA_CHEETAH_SERVER": str(bin_out),
            "KORA_SLM_ENGINE": "cheetah",
            "KORA_SLM_MODEL": str(shard_path),
            "KORA_SLM_PORT": str(free_port),
            "KORA_SLM_IDLE_TTL": "5",
        }
        try:
            q = _run_tool(slm_bin, ["query", "--tier", "1", "--engine", "cheetah", "ping json"], env)
            q_json = json.loads(q.stdout.strip())
            if not q_json.get("ok") or q_json.get("engine") != "cheetah" or "kora-cheetah" not in q_json.get("response", ""):
                raise CheckFailure(f"End-to-end kora-slm-ctl -> kora-cheetah failed: {q_json}")
        finally:
            _run_tool(slm_bin, ["stop"], env, check_rc=False)

    return "kora-cheetah C11 compile + --self-test (Q4_0/b1.58/MoE/FSM/KV-Q8) + kora-slm-ctl E2E HTTP ok"


def main():
    shell_files, python_files, json_files = discover_targets()
    checks = [
        ("Shell syntax (bash -n)", lambda: check_shell_syntax(shell_files)),
        ("Python compile (py_compile)", lambda: check_python_syntax(python_files)),
        ("JSON validation (json.load)", lambda: check_json_files(json_files)),
        ("XML/SVG validation", check_xml_and_svg),
        ("Systemd user ExecStart + bin +x", check_systemd_execstart),
        ("Smoke test kora-agentd", smoke_test_agentd),
        ("Smoke test kora-ru-module", smoke_test_ru_module),
        ("Smoke test kora-privacy", smoke_test_privacy),
        ("Smoke test kora-models & SLM privacy", smoke_test_models_and_slm),
        ("Smoke test kora-code & MCP", smoke_test_kora_code),
        ("Smoke test kora-voice & Waybar v0.5", smoke_test_voice),
        ("Smoke test kora-cheetah & SLM E2E", smoke_test_kora_cheetah),
        ("ARM64 & v0.5.0 build config", check_arm64_and_v05_build),
    ]

    passed = 0
    failed = 0
    for name, fn in checks:
        try:
            msg = fn()
            print(f"[PASS] {name}: {msg}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}")
            failed += 1

    print(f"\nSummary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
