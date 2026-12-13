"""watch_downloads.py — watches ~/Downloads and auto-organises new files.

Usage:
    python3 watch_downloads.py

Log file: ~/Downloads/smart_organizer.log
"""

import asyncio
import logging
import os
import time
from pathlib import Path

try:
    from google.genai.errors import ServerError as _GenaiServerError
except ImportError:
    _GenaiServerError = Exception

from dotenv import load_dotenv

from watchdog.events import FileCreatedEvent, FileMovedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Load GOOGLE_API_KEY from smart_organizer/.env before the ADK client initialises
load_dotenv(Path(__file__).parent / "smart_organizer" / ".env")

from smart_organizer.agent import root_agent

# ── constants ────────────────────────────────────────────────────────────────
WATCH_DIR     = Path.home() / "Downloads"
SKIP_SUFFIXES = {".crdownload", ".tmp", ".part", ".download"}
LOG_FILE      = WATCH_DIR / "smart_organizer.log"

# ── logging setup ─────────────────────────────────────────────────────────────
_fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

_file_handler   = logging.FileHandler(LOG_FILE, encoding="utf-8")
_stream_handler = logging.StreamHandler(stream=__import__("sys").stdout)
_file_handler.setFormatter(_fmt)
_stream_handler.setFormatter(_fmt)

log = logging.getLogger("watcher")   # distinct name — avoids collision with ADK's own loggers
log.setLevel(logging.DEBUG)
log.propagate = False                 # don't let ADK's root logger interfere
log.addHandler(_file_handler)
log.addHandler(_stream_handler)

APP_NAME = "smart_organizer"
USER_ID  = "watcher"

# ── ADK setup ────────────────────────────────────────────────────────────────
session_service = InMemorySessionService()
runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
)


async def _run_agent(filename: str) -> None:
    """Single attempt: create session and stream agent events."""
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    prompt = (
        f"New file in Downloads: '{filename}'. "
        f"Call route_file_to_best_folder(filename='{filename}') to inspect and move it."
    )
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
    ):
        for fc in event.get_function_calls():
            args_str = ", ".join(f"{k}={v!r}" for k, v in fc.args.items())
            log.debug("  [tool call]  %s(%s)", fc.name, args_str)
        for fr in event.get_function_responses():
            response_text = str(fr.response).strip()
            if len(response_text) > 200:
                response_text = response_text[:200] + " …"
            log.debug("  [tool result] %s → %s", fr.name, response_text)
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(
                p.text for p in event.content.parts if hasattr(p, "text") and p.text
            )
            if final_text:
                log.info("[agent] %s", final_text.strip())


async def organise_file(filename: str) -> None:
    """Route a file through the agent with exponential-backoff retry on 503."""
    log.info("─" * 60)
    log.info("[watcher] New file detected: %s", filename)
    log.info("[watcher] Sending to agent …")

    delays = [5, 15, 30]
    for attempt, delay in enumerate(delays, start=1):
        try:
            await _run_agent(filename)
            return
        except _GenaiServerError as exc:
            if "503" in str(exc) and attempt < len(delays):
                log.warning("[watcher] 503 from API — retrying in %ds (attempt %d/%d) …", delay, attempt, len(delays))
                await asyncio.sleep(delay)
            else:
                log.error("[watcher] API error after %d attempt(s): %s", attempt, exc)
                return
        except Exception as exc:
            log.exception("[watcher] Unexpected error for '%s'", filename)
            return


def _should_ignore(path: Path) -> bool:
    """Return True for temp files, hidden files, or anything inside an ignored sub-dir."""
    if path.suffix.lower() in SKIP_SUFFIXES:
        return True
    if path.name.startswith("."):
        return True
    # Ignore files that are not direct children of WATCH_DIR (e.g. inside Organized/)
    if path.parent != WATCH_DIR:
        return True
    return False


class DownloadHandler(FileSystemEventHandler):
    """Fires the async organise_file coroutine for every qualifying new file.

    Debounces repeated events for the same filename within a 5-second window
    — watchdog can fire on_created + on_modified + on_moved for a single
    browser download completing.
    """

    _DEBOUNCE_SECONDS = 5.0

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._loop = loop
        self._seen: dict[str, float] = {}   # filename → last dispatch time

    def _dispatch_file(self, path_str: str) -> None:
        path = Path(path_str)
        if _should_ignore(path):
            return
        now = time.monotonic()
        last = self._seen.get(path.name, 0.0)
        if now - last < self._DEBOUNCE_SECONDS:
            log.debug("[watcher] debounced duplicate event for '%s'", path.name)
            return
        self._seen[path.name] = now
        asyncio.run_coroutine_threadsafe(organise_file(path.name), self._loop)

    def on_created(self, event: FileCreatedEvent) -> None:
        if not event.is_directory:
            self._dispatch_file(event.src_path)

    def on_moved(self, event: FileMovedEvent) -> None:
        if not event.is_directory:
            self._dispatch_file(event.dest_path)


def main() -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    handler  = DownloadHandler(loop)
    observer = Observer()
    observer.schedule(handler, str(WATCH_DIR), recursive=False)
    observer.start()

    log.info("[watcher] Watching %s", WATCH_DIR)
    log.info("[watcher] Logging to %s", LOG_FILE)
    log.info("[watcher] Press Ctrl+C to stop.")

    try:
        loop.run_forever()
    except KeyboardInterrupt:
        log.info("[watcher] Stopping …")
    finally:
        observer.stop()
        observer.join()
        loop.close()


if __name__ == "__main__":
    main()
