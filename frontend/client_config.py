#!/usr/bin/env python3
"""Quick configuration for local coding agents (`pi` and `omp`) pointing at collabosm.

Both `pi` (~/.pi/agent/models.json) and `omp` (~/.omp/agent/models.yml) use the
same OpenAI-compatible provider schema under `providers.<name>`. Writing a
`collabosm` provider pointed at http://127.0.0.1:<port>/v1 with collabosm's
local placeholder key lets either agent talk to whichever GPU recipe is live
(collabosm rewrites the model field on /v1/chat/completions and injects the
real VM API key on the way out).

Stdlib-only: JSON is merged via `json`, and `models.yml` is updated surgically
at the `providers.collabosm` block so every other provider, secret, and comment
in the file stays byte-for-byte untouched.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile

PROVIDER_ID = "collabosm"
DEFAULT_CTX = 262144
DEFAULT_MAX_TOKENS = 32768
ZERO_COST = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}


def build_models(registry: dict | None = None, *, live_model: str | None = None,
                 server: dict | None = None, default_ctx: int = DEFAULT_CTX) -> list[dict]:
    """Model list for the `collabosm` provider: an auto-routed `collabosm` entry
    plus each recipe's served model (and any custom live model)."""
    server = server or {}
    live_ctx = int(server.get("cache_max_tokens") or 0)
    live_win = ((server.get("context") or {}).get("max_positions"))
    if live_ctx and live_win:
        active_ctx = min(live_ctx, int(live_win))
    else:
        active_ctx = int(live_win or live_ctx or default_ctx)

    vis = server.get("vision")
    active_vision = bool(vis.get("available")) if isinstance(vis, dict) else True

    models: list[dict] = [{
        "id": "collabosm",
        "name": ("CollabOSM — %s (Active GPU)" % live_model) if live_model else "CollabOSM (Active GPU)",
        "reasoning": True,
        "input": ["text", "image"] if active_vision else ["text"],
        "contextWindow": active_ctx,
        "maxTokens": min(DEFAULT_MAX_TOKENS, active_ctx),
        "cost": dict(ZERO_COST),
    }]
    seen = {"collabosm"}

    if live_model and live_model not in seen:
        models.append({
            "id": live_model,
            "name": "%s (CollabOSM Live)" % live_model,
            "reasoning": True,
            "input": ["text", "image"] if active_vision else ["text"],
            "contextWindow": active_ctx,
            "maxTokens": min(DEFAULT_MAX_TOKENS, active_ctx),
            "cost": dict(ZERO_COST),
        })
        seen.add(live_model)

    if registry:
        by_model = {m["id"]: m for m in registry.get("models") or []}
        for rec in registry.get("recipes") or []:
            m = by_model.get(rec.get("model"))
            if not m:
                continue
            mid = m.get("served_id") or m.get("id")
            if not mid or mid in seen:
                continue
            seen.add(mid)
            ctx_fact = ((rec.get("facts") or {}).get("context") or {}).get("v")
            ctx = int(ctx_fact) if isinstance(ctx_fact, (int, float)) else int(m.get("native_ctx") or default_ctx)
            vision = bool(m.get("vision", True))
            short = m.get("short") or ""
            label = "%s%s (CollabOSM)" % (m.get("name") or mid, (" " + short) if short else "")
            models.append({
                "id": mid,
                "name": label,
                "reasoning": True,
                "input": ["text", "image"] if vision else ["text"],
                "contextWindow": ctx,
                "maxTokens": min(DEFAULT_MAX_TOKENS, ctx),
                "cost": dict(ZERO_COST),
            })
    return models


def build_provider(base_url: str, api_key: str, *, registry: dict | None = None,
                   live_model: str | None = None, server: dict | None = None,
                   default_ctx: int = DEFAULT_CTX) -> dict:
    return {
        "baseUrl": base_url.rstrip("/"),
        "api": "openai-completions",
        "apiKey": api_key or "sk-collabosm-local",
        "authHeader": True,
        "models": build_models(registry, live_model=live_model, server=server,
                               default_ctx=default_ctx),
    }


# ---- YAML formatting & surgical block editing (stdlib-only) ---------------- #

_YAML_PLAIN_SAFE = re.compile(r"^[A-Za-z0-9._/@:+~-]+$")
_YAML_KEYWORDS = {"true", "false", "null", "yes", "no", "on", "off", "~"}


def _yaml_scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v)
    if (s and _YAML_PLAIN_SAFE.match(s)
            and s.lower() not in _YAML_KEYWORDS
            and not s.startswith(("-", "?", ":"))):
        try:
            float(s)
            return json.dumps(s, ensure_ascii=False)
        except ValueError:
            return s
    return json.dumps(s, ensure_ascii=False)


def _yaml_dump(obj, indent: int = 0) -> list[str]:
    """Serialize a simple dict/list/scalar structure as clean 2-space YAML lines."""
    pad = " " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                lines.append("%s%s:" % (pad, k))
                lines.extend(_yaml_dump(v, indent + 2))
            else:
                lines.append("%s%s: %s" % (pad, k, _yaml_scalar(v)))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and item:
                items = list(item.items())
                k0, v0 = items[0]
                if isinstance(v0, (dict, list)):
                    lines.append("%s- %s:" % (pad, k0))
                    lines.extend(_yaml_dump(v0, indent + 4))
                else:
                    lines.append("%s- %s: %s" % (pad, k0, _yaml_scalar(v0)))
                for k, v in items[1:]:
                    if isinstance(v, (dict, list)):
                        lines.append("%s  %s:" % (pad, k))
                        lines.extend(_yaml_dump(v, indent + 4))
                    else:
                        lines.append("%s  %s: %s" % (pad, k, _yaml_scalar(v)))
            else:
                lines.append("%s- %s" % (pad, _yaml_scalar(item)))
    else:
        lines.append("%s%s" % (pad, _yaml_scalar(obj)))
    return lines


def format_provider_yaml(provider_id: str, provider: dict, indent: int = 2) -> str:
    pad = " " * indent
    lines = ["%s%s:" % (pad, provider_id)] + _yaml_dump(provider, indent + 2)
    return "\n".join(lines) + "\n"


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_blank_or_comment(line: str) -> bool:
    s = line.strip()
    return not s or s.startswith("#")


def _find_yaml_provider_span(lines: list[str], provider_id: str):
    """Locate `providers:` and an optional `provider_id:` block inside it.

    Returns (prov_idx, section_end, child_indent, block_start, block_end).
    `prov_idx` is None if there is no top-level `providers:` key.
    `block_start` / `block_end` are None if `provider_id:` is not present.
    """
    prov_idx = None
    for i, line in enumerate(lines):
        if _is_blank_or_comment(line):
            continue
        if _indent_of(line) == 0 and re.match(r"^providers\s*:\s*(#.*)?$", line.rstrip()):
            prov_idx = i
            break
    if prov_idx is None:
        return None, None, 2, None, None

    section_end = len(lines)
    child_indent = None
    for i in range(prov_idx + 1, len(lines)):
        line = lines[i]
        if _is_blank_or_comment(line):
            continue
        ind = _indent_of(line)
        if ind == 0:
            section_end = i
            break
        if child_indent is None:
            child_indent = ind
    if child_indent is None:
        child_indent = 2

    # Trim trailing blank lines from section_end so new entries attach cleanly.
    insert_at = section_end
    while insert_at > prov_idx + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1

    key_re = re.compile(r"^%s%s\s*:\s*(#.*)?$" % (" " * child_indent, re.escape(provider_id)))
    block_start = block_end = None
    for i in range(prov_idx + 1, section_end):
        if key_re.match(lines[i].rstrip()):
            block_start = i
            j = i + 1
            while j < section_end:
                if not _is_blank_or_comment(lines[j]) and _indent_of(lines[j]) <= child_indent:
                    break
                j += 1
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            block_end = j
            break

    return prov_idx, insert_at, child_indent, block_start, block_end


def inspect_yaml_provider(text: str, provider_id: str = PROVIDER_ID) -> dict:
    """Read whether `provider_id` is in `models.yml` and its `baseUrl` if present."""
    lines = text.splitlines()
    _, _, child_indent, start, end = _find_yaml_provider_span(lines, provider_id)
    if start is None:
        return {"configured": False, "base_url": None}
    base_url = None
    for line in lines[start + 1:end]:
        m = re.match(r"^\s+baseUrl\s*:\s*(.+?)\s*(#.*)?$", line)
        if m:
            raw = m.group(1).strip()
            if (len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"')):
                raw = raw[1:-1]
            base_url = raw.rstrip("/")
            break
    return {"configured": True, "base_url": base_url}


def upsert_yaml_provider(text: str, provider_id: str, provider: dict) -> str:
    """Replace or insert `providers.<provider_id>` without touching any other lines."""
    if not text.strip():
        return "providers:\n" + format_provider_yaml(provider_id, provider, indent=2)
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    prov_idx, insert_at, child_indent, start, end = _find_yaml_provider_span(lines, provider_id)
    block = format_provider_yaml(provider_id, provider, indent=child_indent).splitlines()
    if prov_idx is None:
        while lines and not lines[-1].strip():
            lines.pop()
        out = lines + ["", "providers:"] + block
    elif start is not None:
        out = lines[:start] + block + lines[end:]
    else:
        out = lines[:insert_at] + block + lines[insert_at:]
    return eol.join(out) + eol


def remove_yaml_provider(text: str, provider_id: str = PROVIDER_ID) -> tuple[str, bool]:
    if not text.strip():
        return text, False
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    _, _, _, start, end = _find_yaml_provider_span(lines, provider_id)
    if start is None:
        return text, False
    out = lines[:start] + lines[end:]
    return (eol.join(out) + eol) if out else "", True


# ---- atomic file IO -------------------------------------------------------- #

def _atomic_write(path: str, text: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    mode = None
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        mode = 0o600
    fd, tmp = tempfile.mkstemp(prefix=".collabosm-cfg-", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        if os.name != "nt" and mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


# ---- target discovery, inspect, apply, remove ------------------------------ #

def _target_spec(target: str, home: str | None = None) -> dict:
    home = os.path.expanduser(home or "~")
    if target == "pi":
        agent_dir = os.path.join(home, ".pi", "agent")
        return {
            "id": "pi",
            "name": "pi",
            "dir": agent_dir,
            "path": os.path.join(agent_dir, "models.json"),
            "format": "json",
            "command": "pi --model collabosm/collabosm",
            "binary": "pi",
        }
    if target == "omp":
        agent_dir = os.path.join(home, ".omp", "agent")
        yml = os.path.join(agent_dir, "models.yml")
        js = os.path.join(agent_dir, "models.json")
        if os.path.exists(yml) or not os.path.exists(js):
            path, fmt = yml, "yaml"
        else:
            path, fmt = js, "json"
        return {
            "id": "omp",
            "name": "omp",
            "dir": agent_dir,
            "path": path,
            "format": fmt,
            "command": "omp --model collabosm/collabosm",
            "binary": "omp",
        }
    raise ValueError("unknown client target: %r" % target)


def _display_path(path: str) -> str:
    home = os.path.expanduser("~")
    if path.startswith(home + os.sep):
        return "~" + path[len(home):]
    return path


def inspect_target(target: str, base_url: str, *, home: str | None = None) -> dict:
    spec = _target_spec(target, home=home)
    path = spec["path"]
    detected = os.path.isdir(spec["dir"]) or (home is None and shutil.which(spec["binary"]) is not None)
    configured = False
    current_base = None
    error = None
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as fh:
                raw = fh.read()
            if spec["format"] == "json":
                data = json.loads(raw) if raw.strip() else {}
                prov = (data.get("providers") or {}).get(PROVIDER_ID)
                if isinstance(prov, dict):
                    configured = True
                    current_base = str(prov.get("baseUrl") or "").rstrip("/") or None
            else:
                info = inspect_yaml_provider(raw, PROVIDER_ID)
                configured = info["configured"]
                current_base = info["base_url"]
        except Exception as exc:
            error = "%s: %s" % (type(exc).__name__, exc)
    want_base = base_url.rstrip("/")
    return {
        "id": spec["id"],
        "name": spec["name"],
        "detected": detected,
        "path": _display_path(path),
        "format": spec["format"],
        "configured": configured,
        "up_to_date": bool(configured and current_base == want_base),
        "base_url": current_base,
        "command": spec["command"],
        "error": error,
    }


def status(base_url: str, api_key: str, *, registry: dict | None = None,
           live_model: str | None = None, server: dict | None = None,
           default_ctx: int = DEFAULT_CTX, home: str | None = None) -> dict:
    provider = build_provider(base_url, api_key, registry=registry, live_model=live_model,
                              server=server, default_ctx=default_ctx)
    pi_snippet = json.dumps({"providers": {PROVIDER_ID: provider}}, indent=2, ensure_ascii=False)
    omp_snippet = "providers:\n" + format_provider_yaml(PROVIDER_ID, provider, indent=2)
    return {
        "provider": PROVIDER_ID,
        "base_url": base_url.rstrip("/"),
        "live_model": live_model,
        "models": [m["id"] for m in provider["models"]],
        "targets": {
            "pi": inspect_target("pi", base_url, home=home),
            "omp": inspect_target("omp", base_url, home=home),
        },
        "snippets": {
            "pi": pi_snippet,
            "omp": omp_snippet,
        },
    }


def configure_target(target: str, base_url: str, api_key: str, *,
                     registry: dict | None = None, live_model: str | None = None,
                     server: dict | None = None, default_ctx: int = DEFAULT_CTX,
                     home: str | None = None) -> dict:
    spec = _target_spec(target, home=home)
    provider = build_provider(base_url, api_key, registry=registry, live_model=live_model,
                              server=server, default_ctx=default_ctx)
    path = spec["path"]
    if spec["format"] == "json":
        data = {}
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                raw = fh.read()
            if raw.strip():
                data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("%s top level is not a JSON object" % _display_path(path))
        provs = data.get("providers")
        if not isinstance(provs, dict):
            provs = {}
            data["providers"] = provs
        provs[PROVIDER_ID] = provider
        _atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    else:
        raw = ""
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                raw = fh.read()
        updated = upsert_yaml_provider(raw, PROVIDER_ID, provider)
        _atomic_write(path, updated)
    return inspect_target(target, base_url, home=home)


def remove_target(target: str, base_url: str, *, home: str | None = None) -> dict:
    spec = _target_spec(target, home=home)
    path = spec["path"]
    removed = False
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
        if spec["format"] == "json":
            data = json.loads(raw) if raw.strip() else {}
            provs = data.get("providers") if isinstance(data, dict) else None
            if isinstance(provs, dict) and PROVIDER_ID in provs:
                del provs[PROVIDER_ID]
                _atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
                removed = True
        else:
            updated, removed = remove_yaml_provider(raw, PROVIDER_ID)
            if removed:
                _atomic_write(path, updated)
    info = inspect_target(target, base_url, home=home)
    info["removed"] = removed
    return info
