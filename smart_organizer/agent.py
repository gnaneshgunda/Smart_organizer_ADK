"""agent.py — defines the root_agent for smart_organizer."""

from .config import META_SEARCH_ROOTS, SOURCE
from .tools import (
    build_folder_index,
    find_file,
    inspect_image,
    move_and_rename_file,
    peek_text_file,
    refresh_folder_meta,
    route_file_to_best_folder,
    scan_folder_descriptions,
    validate_move,
    write_folder_meta_tree,
)

from google.adk.agents import Agent

root_agent = Agent(
    model="gemini-2.5-flash",
    name="smart_organizer",
    description="Automatically routes new files from ~/Downloads into the best matching folder.",
    instruction=(
        "You are a smart file-routing assistant.\n"
        f"Watch folder  : {SOURCE}\n"
        f"Search roots  : {[str(r) for r in META_SEARCH_ROOTS]}\n\n"
        "When a new file arrives in Downloads:\n"
        "1. Call route_file_to_best_folder(filename) ONCE — it inspects content, "
        "picks the best existing folder OR creates a new one if nothing fits, "
        "moves the file, and logs the move automatically.\n"
        "2. Do NOT call any other tool before or after — do not retry on success.\n"
        "3. Only if route_file_to_best_folder returns a Blocked/error message, "
        "fall back to move_and_rename_file().\n\n"
        "When asked where a file was sent or to find a file by topic/content, call find_file(query) "
        "— the query can be a partial filename OR a content description like 'pipelining notes'.\n"
        "When asked to rebuild the folder index, call build_folder_index().\n"
        "When asked to write/refresh folder metadata, call write_folder_meta_tree().\n"
        "Always preserve file extensions. Never invent filenames."
    ),
    tools=[
        peek_text_file,
        inspect_image,
        route_file_to_best_folder,
        move_and_rename_file,
        find_file,
        refresh_folder_meta,
        scan_folder_descriptions,
        write_folder_meta_tree,
        build_folder_index,
    ],
    before_tool_callback=validate_move,
)
