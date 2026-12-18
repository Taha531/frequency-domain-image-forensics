"""Tiny CORS-enabled static server for demovideo-attachments, so the page running at
localhost:3000 can fetch a demo file and hand it to the upload input.

Usage: python runners/serve_attachments.py [port]
"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "mainUI1" / "demovideo-attachments"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8899


class CORS(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, *a):
        pass


print(f"serving {ROOT} on http://127.0.0.1:{PORT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT),
                    partial(CORS, directory=str(ROOT))).serve_forever()
