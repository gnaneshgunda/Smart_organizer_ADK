"""smart_organizer/__main__.py — entry point for both CLI and `python -m smart_organizer`.

Usage:
    smart-organizer          # after pip install
    python -m smart_organizer
"""

import asyncio
import logging
import os
import re
import sys
import time
from pathlib import Path

try:
    from google.genai.errors import ServerError as _GenaiServerError
except ImportError:
    _GenaiServerError = Exception  # type: ignore

# Load .env from the package directory (works whether installed or run from source)
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from watchdog.events import FileCreatedEvent, FileMovedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .agent import root_agent

# ── constants ─────────────────────────────────────────────────────────────────
WATCH_DIR     = Path.home() / "Downloads"
SKIP_SUFFIXES = {".crdownload", ".tmp", ".part", ".download"}
LOG_FILE      = WATCH_DIR / "smart_organizer.log"

# ── logging ───────────────────────────────────────────────────────────────────
_fmt = logging.Formatter(
    "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_sh = logging.StreamHandler(stream=sys.stdout)
_fh.setFormatter(_fmt)
_sh.setFormatter(_fmt)

log = logging.getLogger("watcher")
log.setLevel(logging.DEBUG)
log.propagate = False
log.addHandler(_fh)
log.addHandler(_sh)

# ── ADK setup ─────────────────────────────────────────────────────────────────
APP_NAME = "smart_organizer"
USER_ID  = "watcher"

session_service = InMemorySessionService()
runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)


# ── agent runner ──────────────────────────────────────────────────────────────

async def _run_agent(filename: str) -> bool:
    """Run one agent session. Returns True if the file was successfully moved."""
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    prompt  = (
        f"New file in Downloads: '{filename}'. "
        f"Call route_file_to_best_folder(filename='{filename}') to inspect and move it."
    )
    moved = False

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
    ):
        for fc in event.get_function_calls():
            args_str = ", ".join(f"{k}={v!r}" for k, v in fc.args.items())
            log.debug("  → calling %s(%s)", fc.name, args_str)

        for fr in event.get_function_responses():
            raw = str(fr.response).strip()
            m = re.search(r"Moved '(.+?)' → (.+?)(?:\s+\[|$)", raw)
            if m:
                moved = True
                log.info("  ✓ moved  : %s", m.group(1))
                log.info("  ✓ dest   : %s", m.group(2).strip())
            elif "Skipped" in raw:
                moved = True
                log.info("  ⚠ skipped: %s", raw[:120])
            elif "Blocked" in raw or "not found" in raw.lower():
                log.warning("  ✗ %s", raw[:200])
            else:
                log.debug("  [%s] %s", fr.name, raw[:200])

    return moved


async def organise_file(filename: str) -> None:
    log.info("─" * 60)
    log.info("file     : %s", filename)

    delays = [5, 15, 30]
    for attempt, delay in enumerate(delays, start=1):
        try:
            moved = await _run_agent(filename)
            if moved:
                return
            return
        except _GenaiServerError as exc:
            if "503" in str(exc) and attempt < len(delays):
                if not (WATCH_DIR / filename).is_file():
                    log.info("  503 after successful move — not retrying")
                    return
                log.warning("503 from API — retry in %ds (%d/%d)", delay, attempt, len(delays))
                await asyncio.sleep(delay)
            else:
                log.error("API error after %d attempt(s): %s", attempt, exc)
                return
        except Exception:
            log.exception("unexpected error for '%s'", filename)
            return


# ── watchdog handler ──────────────────────────────────────────────────────────

def _should_ignore(path: Path) -> bool:
    return (
        path.suffix.lower() in SKIP_SUFFIXES
        or path.name.startswith(".")
        or path.parent != WATCH_DIR
    )


def _fingerprint(path: Path) -> str:
    try:
        st = path.stat()
        return f"{st.st_ino}:{st.st_size}"
    except OSError:
        return path.name


class DownloadHandler(FileSystemEventHandler):
    _DEBOUNCE = 10.0

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._loop = loop
        self._seen: dict[str, float] = {}

    def _dispatch(self, path: Path) -> None:
        if _should_ignore(path):
            return
        fp  = _fingerprint(path)
        now = time.monotonic()
        if now - self._seen.get(fp, 0.0) < self._DEBOUNCE:
            log.debug("debounced '%s' (fp=%s)", path.name, fp)
            return
        self._seen[fp] = now
        asyncio.run_coroutine_threadsafe(organise_file(path.name), self._loop)

    def on_created(self, event: FileCreatedEvent) -> None:
        if not event.is_directory:
            self._dispatch(Path(event.src_path))

    def on_moved(self, event: FileMovedEvent) -> None:
        if not event.is_directory:
            self._dispatch(Path(event.dest_path))


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    observer = Observer()
    observer.schedule(DownloadHandler(loop), str(WATCH_DIR), recursive=False)
    observer.start()

    log.info("watching : %s", WATCH_DIR)
    log.info("log file : %s", LOG_FILE)
    log.info("press Ctrl+C to stop")

    try:
        loop.run_forever()
    except KeyboardInterrupt:
        log.info("stopping …")
    finally:
        observer.stop()
        observer.join()
        loop.close()


if __name__ == "__main__":
    main()
