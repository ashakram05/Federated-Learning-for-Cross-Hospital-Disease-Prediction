"""Launch a temporary local Streamlit server, check health, then stop it."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with Path("dashboard-smoke.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard.py",
                                    "--server.headless=true", "--server.address=127.0.0.1",
                                    f"--server.port={port}", "--browser.gatherUsageStats=false"],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Streamlit exited; see dashboard-smoke.log")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as response:
                        status = response.status
                        body = response.read().decode()
                    if status == 200 and body.strip() == "ok":
                        result = {"server_health": "passed", "http_status": status,
                                  "health_response": body, "temporary_server": True}
                        Path("results/dashboard_smoke.json").write_text(json.dumps(result, indent=2) + "\n")
                        print(json.dumps(result))
                        return
                except OSError:
                    pass
                time.sleep(0.5)
            raise TimeoutError("Streamlit health check did not pass within 45 seconds")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    main()
