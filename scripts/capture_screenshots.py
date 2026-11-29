#!/usr/bin/env python3
"""Capture 2x Retina README screenshots against a temporary --mock colabllm server.

Usage:
    .venv/bin/python scripts/capture_screenshots.py
"""
from __future__ import annotations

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
IMG_DIR = ROOT / "docs" / "images"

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
const snap = async (name) => {
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(path.join(outDir, name), Buffer.from(data, 'base64'));
  console.log('saved:', name);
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
    await snap('workbench-ui.png');

    // 2. Dark Terminal theme with Theme Picker open
    await evalJS("setTheme('dark-terminal');");
    await wait(350);
    await evalJS("document.getElementById('theme-trigger').click();");
    await wait(300);
    await snap('themes-terminal.png');
    await evalJS("try { document.getElementById('theme-menu').hidePopover(); } catch (e) {}");
    await wait(200);

    // 3. Everforest theme with Multi-Strategy VM Request modal open
    await evalJS("setTheme('forest'); vmReqForm.mode = 'race'; vmReqForm.targets = [{accelerator:'G4',shape:'st'},{accelerator:'A100',shape:'hm'},{accelerator:'H100',shape:'st'}]; openVmReqDialog();");
    await wait(350);
    await snap('vm-request-strategies.png');
    await evalJS("document.getElementById('vm-req-dialog').close();");
    await wait(200);

    // 4. Expanded Pareto Frontier dialog (Obsidian Dark)
    await evalJS("setTheme('dark'); document.querySelector('[data-act=\"pareto-open\"]').click();");
    await wait(350);
    await snap('pareto-frontier.png');
    await evalJS("document.getElementById('pareto-dialog').close();");
    await wait(200);

    // 5. Command Palette (Cmd+K) searching Gemma 4
    await evalJS("openCmdDialog(); const i = document.getElementById('cmd-input'); i.value = 'gemma'; i.dispatchEvent(new Event('input'));");
    await wait(300);
    await snap('command-palette.png');
    await evalJS("document.getElementById('cmd-dialog').close();");
    await wait(200);

    // 6. Help & Keyboard Shortcuts (?)
    await evalJS("openHelpDialog(); const ep = document.querySelector('#help-dialog .help-card .mono'); if (ep) ep.textContent = 'http://127.0.0.1:3020/v1';");
    await wait(300);
    await snap('help-shortcuts.png');
    await evalJS("document.getElementById('help-dialog').close();");

    ws.close();
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
};
"""


def main() -> int:
    chrome_bin = _find_chrome()
    node_bin = _find_node()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    app_port = _free_port()
    cdp_port = _free_port()

    srv = subprocess.Popen(
        [sys.executable, str(ROOT / "frontend" / "colabllm.py"),
         "--mock", "--no-browser", "--no-shortcut", "--port", str(app_port)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    user_dir = tempfile.mkdtemp(prefix="colabllm-shots-")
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

        res = subprocess.run(
            [node_bin, "-e", CDP_SCRIPT, ws_url, f"http://127.0.0.1:{app_port}/", str(IMG_DIR)],
            capture_output=True, text=True, timeout=45,
        )
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, file=sys.stderr, end="")
        return res.returncode
    finally:
        chrome.terminate()
        srv.terminate()
        for p in (srv, chrome):
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        shutil.rmtree(user_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
