"""watch_downloads.py — watches ~/Downloads/Test_Sandbox and auto-organises new files.

Usage:
    python3 watch_downloads.py
"""

import asyncio
import os
import time
from pathlib import Path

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

APP_NAME = "smart_organizer"
USER_ID  = "watcher"

# ── ADK setup ────────────────────────────────────────────────────────────────
session_service = InMemorySessionService()
runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
)


async def organise_file(filename: str) -> None:
    """Create a fresh session and ask the agent to organise one specific file."""
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)

    prompt = (
        f"A new file just arrived in Downloads: '{filename}'. "
        "Peek at its content to understand what it is, then call "
        "route_file_to_best_folder to move it to the best matching folder "
        "on the system (e.g. semester-5/COA for COA slides, Desktop/DSA for "
        "algorithm notes, etc)."
    )

    print(f"\n{'─' * 60}")
    print(f"[watcher] New file detected: {filename}")
    print(f"[watcher] Sending to agent …")
    print(f"{'─' * 60}")

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part(text=prompt)],
        ),
    ):
        # Tool call — show which tool the agent is invoking and with what args
        for fc in event.get_function_calls():
            args_str = ", ".join(f"{k}={v!r}" for k, v in fc.args.items())
            print(f"  [tool call]  {fc.name}({args_str})")

        # Tool response — show what the tool returned
        for fr in event.get_function_responses():
            response_text = str(fr.response).strip()
            # Truncate long responses (e.g. peek_text_file output) for readability
            if len(response_text) > 200:
                response_text = response_text[:200] + " …"
            print(f"  [tool result] {fr.name} → {response_text}")

        # Final text response from the agent
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(
                p.text for p in event.content.parts if hasattr(p, "text") and p.text
            )
            if final_text:
                print(f"\n[agent] {final_text.strip()}")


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
    """Fires the async organise_file coroutine for every qualifying new file."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._loop = loop

    def _dispatch_file(self, path_str: str) -> None:
        path = Path(path_str)
        if _should_ignore(path):
            return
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

    print(f"[watcher] Watching {WATCH_DIR}")
    print("[watcher] Press Ctrl+C to stop.\n")

    try:
        # Keep the event loop running so coroutines dispatched from the
        # watchdog thread can execute.
        loop.run_forever()
    except KeyboardInterrupt:
        print("\n[watcher] Stopping …")
    finally:
        observer.stop()
        observer.join()
        loop.close()


if __name__ == "__main__":
    main()
