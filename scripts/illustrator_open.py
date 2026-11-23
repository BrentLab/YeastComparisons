"""Open an SVG in Adobe Illustrator once, safely, and optionally export a PNG preview of it.

    uv run scripts/illustrator_open.py <file.svg> [--png out.png] [--scale 100]

Why this exists: Illustrator imports a big SVG slowly (an "Importing SVG file..." progress dialog), and
AppleScript's default 2-minute AppleEvent timeout used to make the call fail while the import was still
running. Re-sending the open then queued a second import and wedged the app. So this script

  1. takes a lock, so two copies of it can never run together (a second one exits at once);
  2. refuses to send anything until Illustrator answers a trivial ping (``app.documents.length``) and no other
     osascript is running;
  3. sends exactly ONE open command, wrapped in ``with timeout of 900 seconds`` so the call outlasts the import;
  4. never retries: if the call fails it only polls with the harmless ping and reports the document count.

The command closes any open documents WITHOUT saving before it opens the file.
"""

import argparse
import fcntl
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP_ID = "com.adobe.illustrator"
LOCK = Path(tempfile.gettempdir()) / "illustrator_open.lock"
PING_TIMEOUT = 15  # s: a healthy Illustrator answers this in well under a second
IDLE_WAIT = 180  # s to wait for an Illustrator that is busy with someone else's work
OPEN_TIMEOUT = 900  # s allowed for the one open command


def osascript(js: str, timeout: int, event_timeout: int | None = None) -> str:
    """Run one line of Illustrator JavaScript through osascript."""
    with tempfile.NamedTemporaryFile("w", suffix=".jsx", delete=False) as f:
        f.write(js)
    read = f'(read (POSIX file "{f.name}"))'
    cmd = f'tell application id "{APP_ID}" to do javascript {read}'
    if event_timeout:
        cmd = f'with timeout of {event_timeout} seconds\n{cmd}\nend timeout'
    try:
        out = subprocess.run(["osascript", "-e", cmd], capture_output=True, text=True, timeout=timeout)
    finally:
        Path(f.name).unlink(missing_ok=True)
    if out.returncode:
        raise RuntimeError(out.stderr.strip())
    return out.stdout.strip()


def ping() -> int | None:
    """Number of open documents, or None if Illustrator does not answer promptly."""
    try:
        return int(osascript("app.documents.length", PING_TIMEOUT, PING_TIMEOUT))
    except (RuntimeError, subprocess.TimeoutExpired, ValueError):
        return None


def other_osascripts() -> list[str]:
    out = subprocess.run(["pgrep", "-fl", "osascript"], capture_output=True, text=True).stdout
    mine = str(subprocess.os.getpid())
    return [line for line in out.splitlines() if line and not line.startswith(mine)]


def wait_idle() -> int:
    deadline = time.time() + IDLE_WAIT
    while time.time() < deadline:
        if not other_osascripts() and (n := ping()) is not None:
            return n
        time.sleep(3)
    sys.exit("Illustrator is not responding (busy importing, or a dialog is open). Nothing was sent; "
             "clear any dialog, then run this again.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("svg", type=Path)
    ap.add_argument("--png", type=Path, help="also export a PNG preview of the opened document")
    ap.add_argument("--scale", type=int, default=100, help="PNG scale in percent")
    a = ap.parse_args()
    svg = a.svg.resolve()
    if not svg.exists():
        sys.exit(f"{svg} not found")
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another illustrator_open.py is already running; not sending a second open")
    n = wait_idle()
    print(f"Illustrator idle ({n} documents open); sending ONE open command")
    export = ""
    if a.png:
        export = (f'var o = new ExportOptionsPNG24(); o.antiAliasing = true; o.artBoardClipping = true; '
                  f'o.horizontalScale = {a.scale}; o.verticalScale = {a.scale}; o.transparency = false; '
                  f'd.exportFile(new File("{a.png.resolve()}"), ExportType.PNG24, o);')
    js = ("while (app.documents.length > 0) { app.activeDocument.close(SaveOptions.DONOTSAVECHANGES); }"
          f'var d = app.open(new File("{svg}")); {export} "opened " + d.name + " " + d.width + "x" + d.height;')
    try:
        print(osascript(js, OPEN_TIMEOUT + 60, OPEN_TIMEOUT))
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        # Do NOT resend. The import may still be running; only ping (harmless) and report.
        print(f"open command did not return cleanly ({e}); not retrying. Polling with the ping only...")
        for _ in range(40):
            if (n := ping()) is not None:
                print(f"Illustrator answers again: {n} document(s) open")
                break
            time.sleep(5)
        else:
            sys.exit("Illustrator still busy after 200 s; check for a progress dialog and click Stop")


if __name__ == "__main__":
    main()
