"""Sets MIRA up on first use, then starts it and opens the browser.

    py -3.13 start.py [--port 8080] [--no-browser]

Uses only the standard library, because it runs before anything is installed.
"""

import argparse
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
FRONTEND = ROOT / "frontend"
# TensorFlow's longest file adds 188 characters, and Windows stops at 260 unless long paths are enabled.
MAX_ROOT = 70


def run(step: str, *command: str | Path, cwd: Path = ROOT) -> None:
    print(step, flush=True)
    code = subprocess.run([str(part) for part in command], cwd=cwd).returncode  # noqa: S603
    if code != 0:
        sys.exit(f"{step}: failed (exit code {code}). See the messages above.")


def long_paths_enabled() -> bool:
    if sys.platform != "win32":
        return True
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def install_python_packages() -> None:
    if not PYTHON.exists():
        if sys.version_info[:2] not in ((3, 12), (3, 13)):
            sys.exit("Python 3.12 or 3.13 is needed: https://www.python.org/downloads/")
        run("Creating the Python environment", sys.executable, "-m", "venv", VENV)
    # Install again only when the pinned versions change.
    pins = b"".join((ROOT / name).read_bytes() for name in ("requirements.txt", "constraints.txt"))
    wanted, stamp = hashlib.sha256(pins).hexdigest(), VENV / "mira-installed.txt"
    if not stamp.exists() or stamp.read_text().strip() != wanted:
        if len(str(ROOT)) > MAX_ROOT and not long_paths_enabled():
            sys.exit(
                f"This folder's path is too long for Windows ({len(str(ROOT))} characters, at most {MAX_ROOT}). Move MIRA to a shorter one, such as C:\\MIRA."
            )
        pip = (PYTHON, "-m", "pip", "install", "-q", "--disable-pip-version-check")
        run("Installing Python packages (several minutes the first time)", *pip, "-r", "requirements.txt", "-c", "constraints.txt")
        stamp.write_text(wanted)


def build_interface() -> None:
    """Build when the interface is missing or older than its source."""
    built = FRONTEND / "dist" / "index.html"
    sources = [FRONTEND / name for name in ("package-lock.json", "index.html", "vite.config.ts")]
    sources += [path for folder in ("src", "public") for path in (FRONTEND / folder).rglob("*") if path.is_file()]
    if built.exists() and built.stat().st_mtime >= max(path.stat().st_mtime for path in sources):
        return
    npm = shutil.which("npm")
    if not npm:
        sys.exit("Node.js 24 is needed to build the interface: https://nodejs.org/")
    run("Installing the interface packages", npm, "ci", "--no-audit", "--no-fund", cwd=FRONTEND)
    run("Building the interface", npm, "run", "build", cwd=FRONTEND)


def port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def open_when_ready(url: str) -> None:
    for _ in range(90):
        try:
            urllib.request.urlopen(f"{url}/api/v1/health", timeout=2).close()  # noqa: S310
        except OSError:
            time.sleep(1)
        else:
            webbrowser.open(url)
            return


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up and start MIRA.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    options = parser.parse_args()

    if port_in_use(options.port):
        sys.exit(f"Port {options.port} is in use. Try: py -3.13 start.py --port 8080")
    install_python_packages()
    build_interface()

    url = f"http://localhost:{options.port}"
    print(f"Starting MIRA at {url} (about 20 seconds). Press Ctrl+C to stop.", flush=True)
    if not options.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    server = [str(PYTHON), "-m", "uvicorn", "backend.app.main:app", "--port", str(options.port)]
    try:
        return subprocess.run(server, cwd=ROOT).returncode  # noqa: S603
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
