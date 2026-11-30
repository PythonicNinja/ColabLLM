#!/usr/bin/env python3
"""Capture 2x Retina WebP README screenshots against a temporary --mock colabllm server.

By default, screenshots are written to `.tmp/screenshots/*.webp` (gitignored so `master`
never accumulates binary screenshot blobs). Pass `--publish-assets` to write them to a
single-commit orphan `assets` branch (and `--push` to force-push `origin assets`).

Usage:
    python3 scripts/capture_screenshots.py
    python3 scripts/capture_screenshots.py --publish-assets [--push]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT / ".tmp" / "screenshots"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
]


def _find_chrome() -> str:
    for cand in CHROME_CANDIDATES:
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("Google Chrome / Chromium not found on this machine.")


def _find_node() -> str:
    for cand in ("/opt/homebrew/bin/node", shutil.which("node") or ""):
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("Node.js (v22+ with global WebSocket) is required to drive CDP.")


def _find_cwebp() -> str | None:
    for cand in ("/opt/homebrew/bin/cwebp", shutil.which("cwebp") or ""):
        if cand and os.path.exists(cand):
            return cand
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


CDP_SCRIPT = r"""
const fs = require('fs');
const path = require('path');
const ws = new WebSocket(process.argv[1]);
const appUrl = process.argv[2];
const outDir = process.argv[3];
const fmt = process.argv[4] || 'png';
let seq = 0;
const pending = new Map();

ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) {
    const { res, rej } = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) rej(new Error(m.error.message));
    else res(m.result);
  }
};

const send = (method, params = {}) => new Promise((res, rej) => {
  const id = ++seq;
  pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params }));
});
const evalJS = (expression) => send('Runtime.evaluate', { expression, awaitPromise: true });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const snap = async (stem) => {
  const params = fmt === 'webp' ? { format: 'webp', quality: 86 } : { format: 'png' };
  const { data } = await send('Page.captureScreenshot', params);
  const name = stem + '.' + fmt;
  fs.writeFileSync(path.join(outDir, name), Buffer.from(data, 'base64'));
  console.log('captured:', name);
};

ws.onopen = async () => {
  try {
    await send('Page.enable');
    await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', {
      width: 1440, height: 940, deviceScaleFactor: 2, mobile: false,
    });
    await send('Page.navigate', { url: appUrl });
    await wait(2400);
    await evalJS("document.fonts ? document.fonts.ready : Promise.resolve()");

    // 1. Hero Workbench UI (unified Obsidian Dark + collapsed main-stage Pareto bar above chat)
    await evalJS("setTheme('dark'); stageParetoOpen = false; render();");
    await wait(500);
    await snap('workbench-ui');

    // 2. Dark Terminal theme with Theme Picker open
    await evalJS("setTheme('dark-terminal');");
    await wait(350);
    await evalJS("document.getElementById('theme-trigger').click();");
    await wait(300);
    await snap('themes-terminal');
    await evalJS("try { document.getElementById('theme-menu').hidePopover(); } catch (e) {}");
    await wait(200);

    // 3. Everforest theme with Multi-Strategy VM Request modal open
    await evalJS("setTheme('forest'); vmReqForm.mode = 'race'; vmReqForm.targets = [{accelerator:'G4',shape:'st'},{accelerator:'A100',shape:'hm'},{accelerator:'H100',shape:'st'}]; openVmReqDialog();");
    await wait(350);
    await snap('vm-request-strategies');
    await evalJS("document.getElementById('vm-req-dialog').close();");
    await wait(200);

    // 4. Expanded Pareto Frontier dialog (Obsidian Dark)
    await evalJS("setTheme('dark'); document.querySelector('[data-act=\"pareto-open\"]').click();");
    await wait(350);
    await snap('pareto-frontier');
    await evalJS("document.getElementById('pareto-dialog').close();");
    await wait(200);

    // 5. Command Palette (Cmd+K) searching Gemma 4
    await evalJS("openCmdDialog(); const i = document.getElementById('cmd-input'); i.value = 'gemma'; i.dispatchEvent(new Event('input'));");
    await wait(300);
    await snap('command-palette');
    await evalJS("document.getElementById('cmd-dialog').close();");
    await wait(200);

    // 6. Help & Keyboard Shortcuts (?)
    await evalJS("openHelpDialog(); const ep = document.querySelector('#help-dialog .help-card .mono'); if (ep) ep.textContent = 'http://127.0.0.1:3020/v1';");
    await wait(300);
    await snap('help-shortcuts');
    await evalJS("document.getElementById('help-dialog').close();");

    ws.close();
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
};
"""


def _publish_orphan_assets(img_dir: Path, branch: str = "assets", push: bool = False) -> None:
    """Create/replace a single-commit orphan branch containing only the WebP screenshots."""
    webps = sorted(img_dir.glob("*.webp"))
    if not webps:
        raise SystemExit(f"No .webp files found in {img_dir}")
    wt = Path(tempfile.mkdtemp(prefix="colabllm-assets-wt-"))
    try:
        # Create a detached worktree, then switch it to a fresh orphan branch so history is always 1 commit.
        subprocess.run(["git", "worktree", "add", "--detach", str(wt)], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        tmp_branch = f"_tmp_{branch}_{os.getpid()}"
        subprocess.run(["git", "checkout", "--orphan", tmp_branch], cwd=wt, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["git", "rm", "-rf", "."], cwd=wt, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for p in webps:
            shutil.copy2(p, wt / p.name)
        subprocess.run(["git", "add", "."], cwd=wt, check=True)
        subprocess.run(["git", "commit", "-m", "Update WebP README screenshots"], cwd=wt, check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run(["git", "branch", "-f", branch, tmp_branch], cwd=wt, check=True)
        subprocess.run(["git", "checkout", "--detach", branch], cwd=wt, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["git", "branch", "-D", tmp_branch], cwd=wt, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        total_kb = sum(p.stat().st_size for p in webps) // 1024
        print(f"updated orphan branch '{branch}' with {len(webps)} WebP files ({total_kb} KB total)")
        if push:
            subprocess.run(["git", "push", "--force", "origin", branch], cwd=ROOT, check=True)
            print(f"pushed origin/{branch}")
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(wt, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Capture WebP screenshots for ColabLLM README.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="Output directory for .webp files (default: .tmp/screenshots)")
    ap.add_argument("--quality", type=int, default=84, help="WebP quality (default: 84)")
    ap.add_argument("--publish-assets", action="store_true",
                    help="Commit captured .webp files to a single-commit orphan `assets` branch")
    ap.add_argument("--branch", default="assets", help="Orphan branch name (default: assets)")
    ap.add_argument("--push", action="store_true",
                    help="Force-push the orphan assets branch to origin (requires --publish-assets)")
    args = ap.parse_args(argv)

    chrome_bin = _find_chrome()
    node_bin = _find_node()
    cwebp_bin = _find_cwebp()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    app_port = _free_port()
    cdp_port = _free_port()

    srv = subprocess.Popen(
        [sys.executable, str(ROOT / "frontend" / "colabllm.py"),
         "--mock", "--no-browser", "--no-shortcut", "--port", str(app_port)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    user_dir = tempfile.mkdtemp(prefix="colabllm-shots-")
    raw_dir = Path(tempfile.mkdtemp(prefix="colabllm-raw-")) if cwebp_bin else out_dir
    chrome = subprocess.Popen(
        [chrome_bin, "--headless=new", "--disable-gpu", "--no-first-run",
         "--no-default-browser-check", f"--remote-debugging-port={cdp_port}",
         f"--user-data-dir={user_dir}", "--window-size=1440,940",
         "--force-device-scale-factor=2", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{app_port}/healthz", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise SystemExit("Mock colabllm server did not start.")

        ws_url = None
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1) as r:
                    for tab in json.loads(r.read()):
                        if tab.get("type") == "page" and tab.get("webSocketDebuggerUrl"):
                            ws_url = tab["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.15)
        if not ws_url:
            raise SystemExit("Chrome CDP websocket did not become ready.")

        cdp_fmt = "png" if cwebp_bin else "webp"
        res = subprocess.run(
            [node_bin, "-e", CDP_SCRIPT, ws_url, f"http://127.0.0.1:{app_port}/", str(raw_dir), cdp_fmt],
            capture_output=True, text=True, timeout=45,
        )
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, file=sys.stderr, end="")
        if res.returncode != 0:
            return res.returncode

        if cwebp_bin:
            total = 0
            for png in sorted(raw_dir.glob("*.png")):
                dst = out_dir / (png.stem + ".webp")
                subprocess.run(
                    [cwebp_bin, "-quiet", "-q", str(args.quality), "-m", "6", "-sharp_yuv",
                     str(png), "-o", str(dst)],
                    check=True,
                )
                sz = dst.stat().st_size
                total += sz
                print(f"encoded: {dst.name} ({sz // 1024} KB)")
            print(f"total WebP size: {total // 1024} KB")

        if args.publish_assets:
            _publish_orphan_assets(out_dir, branch=args.branch, push=args.push)
        return 0
    finally:
        chrome.terminate()
        srv.terminate()
        for p in (srv, chrome):
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        shutil.rmtree(user_dir, ignore_errors=True)
        if cwebp_bin and raw_dir != out_dir:
            shutil.rmtree(raw_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
