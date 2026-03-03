#!/usr/bin/env python3
"""
Dashboard Launcher
==================
1. Exports all pipeline results to dashboard/data.json
2. Serves the dashboard on http://localhost:9000
3. Opens the browser automatically
"""

import json
import os
import sys
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from functools import partial

# Ensure project root is in path
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


class DashboardHandler(SimpleHTTPRequestHandler):
    """Serve static files from dashboard/ and pipe /api/data to data.json."""

    def __init__(self, *args, data_json: str = "", **kwargs):
        self._data_json = data_json
        super().__init__(*args, directory=str(ROOT / "dashboard"), **kwargs)

    def do_GET(self):
        if self.path == "/api/data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(self._data_json.encode("utf-8"))
        elif self.path == "/" or self.path == "":
            self.path = "/index.html"
            super().do_GET()
        else:
            super().do_GET()

    def log_message(self, format, *args):
        """Suppress per-request logging."""
        pass


def main():
    port = 9000

    # ── Step 1: Export data ──
    data_path = ROOT / "dashboard" / "data.json"
    if not data_path.exists():
        print("━" * 52)
        print("  Generating dashboard data from pipeline results...")
        print("━" * 52)
        from src.dashboard_data import export_dashboard_data
        export_dashboard_data(str(data_path))
    else:
        print(f"  Using cached data → {data_path}")

    data_json = data_path.read_text()

    # ── Step 2: Serve ──
    handler = partial(DashboardHandler, data_json=data_json)
    server = HTTPServer(("0.0.0.0", port), handler)

    print()
    print("━" * 52)
    print(f"  🚀 Credit Risk Dashboard")
    print(f"     http://localhost:{port}")
    print(f"  Press Ctrl+C to stop")
    print("━" * 52)
    print()

    webbrowser.open(f"http://localhost:{port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Dashboard stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
