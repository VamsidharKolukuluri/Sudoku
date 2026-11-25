"""Screenshot the browser demo mid-solve and read its live-link metrics.

Drives headless Chrome over the DevTools protocol (stdlib only: a minimal
WebSocket client), because ``chrome --screenshot`` waits for the network to go
idle and an open event stream never does.

    uv run sudoku-ga web --port 8765 &
    uv run python docs/capture_demo.py "http://127.0.0.1:8765/?set=top95&i=12&limit=6&autorun=1" \
        --wait 3 --out docs/web_demo.png
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from urllib.parse import urlparse

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class CDP:
    def __init__(self, ws_url: str):
        u = urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname, u.port))
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (
                f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += self.sock.recv(1)
        if b" 101 " not in resp.split(b"\r\n")[0]:
            raise RuntimeError(resp.decode(errors="replace"))
        self.next_id = 0

    def _send(self, text: str) -> None:
        data = text.encode()
        mask = os.urandom(4)
        n = len(data)
        head = bytes([0x81])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _recv_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("devtools socket closed")
            buf += chunk
        return buf

    def _recv(self) -> str:
        parts = []
        while True:
            b0, b1 = self._recv_exact(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recv_exact(8))[0]
            parts.append(self._recv_exact(n))
            if b0 & 0x80:
                return b"".join(parts).decode()

    def call(self, method: str, **params):
        self.next_id += 1
        self._send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self._recv())
            if msg.get("id") == self.next_id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--wait", type=float, default=3.0, help="seconds after load")
    ap.add_argument("--out", default="docs/web_demo.png")
    ap.add_argument("--size", default="1400,900")
    ap.add_argument("--dark", action="store_true")
    args = ap.parse_args()
    port = 9333
    w, h = (int(v) for v in args.size.split(","))
    with tempfile.TemporaryDirectory() as profile:
        proc = subprocess.Popen(
            [
                CHROME,
                "--headless",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={profile}",
                f"--window-size={w},{h}",
                "--hide-scrollbars",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                    break
                except OSError:
                    time.sleep(0.1)
            page = next(t for t in tabs if t["type"] == "page")
            cdp = CDP(page["webSocketDebuggerUrl"])
            cdp.call(
                "Emulation.setDeviceMetricsOverride",
                width=w,
                height=h,
                deviceScaleFactor=1,
                mobile=False,
            )
            scheme = "dark" if args.dark else "light"
            cdp.call(
                "Emulation.setEmulatedMedia",
                features=[{"name": "prefers-color-scheme", "value": scheme}],
            )
            cdp.call("Page.navigate", url=args.url)
            time.sleep(args.wait)
            js = (
                "JSON.stringify({...document.body.dataset, status: $('status').textContent, "
                "fcp_ms: Math.round((performance.getEntriesByName('first-contentful-paint')[0]"
                "|| {}).startTime || -1)})"
            )
            metrics = cdp.call("Runtime.evaluate", expression=js, returnByValue=True)
            png = cdp.call("Page.captureScreenshot", format="png")["data"]
            with open(args.out, "wb") as f:
                f.write(base64.b64decode(png))
            print(metrics["result"].get("value", metrics))
        finally:
            proc.terminate()
            proc.wait()


if __name__ == "__main__":
    main()
