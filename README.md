# Smart Organizer

Watches `~/Downloads` and automatically moves every new file into the most semantically relevant folder on your system — no rules, no manual sorting.

When a file lands in Downloads, the agent reads its content (PDF text, PowerPoint slides, Word paragraphs, image vision, plain text), embeds that description into a vector, ranks every known folder by cosine similarity, and asks Gemini to confirm the best match from the top candidates. The file is then moved and the destination folder's metadata is updated.

---

## How it works — step by step

```
~/Downloads/Module 9.pptx appears
        │
        ▼
[watchdog] on_created fires
        │
        ▼
[watch_downloads.py] dispatches organise_file(filename) to async loop
        │
        ▼
[ADK Runner] sends prompt to root_agent:
  "Call route_file_to_best_folder(filename='Module 9.pptx')"
        │
        ▼
[tools.py] route_file_to_best_folder()
  ├── 1. inspector.py  → extract text from first 5 slides via python-pptx
  │         "Computer Organization and Architecture | IIT Kharagpur |
  │          Module 9 | Input-Output Systems | DMA | Pipelining ..."
  │
  ├── 2. embeddings.py → embed(file_description)
  │         query vector [0.021, -0.043, ...] (3072 dims)
  │
  ├── 3. embeddings.py → cosine rank all 37 folders in ~/.smart_organizer_index.json
  │         #1  COA               score 0.91
  │         #2  COA_Lab           score 0.84
  │         #3  Ubiquitous Comp.  score 0.71
  │         #4  Compilers         score 0.68
  │         #5  Algorithms-II     score 0.65
  │
  ├── 4. Gemini gemini-2.5-flash → pick best from top-5
  │         → /home/.../Semesters/semester-5/COA
  │
  └── 5. shutil.move + metadata.refresh_folder_meta()
        │
        ▼
[watcher] "Moved 'Module 9.pptx' → .../semester-5/COA/Module 9.pptx"
```

---

## Project structure

```
AI_agents/
├── watch_downloads.py          # entry point — watchdog + ADK runner
└── smart_organizer/
    ├── agent.py                # root_agent definition (imports from tools.py)
    ├── config.py               # all path constants and file-type sets
    ├── keywords.py             # extract topic keywords from filenames
    ├── embeddings.py           # embed, cosine, build_folder_index, retrieve_top_k
    ├── inspector.py            # inspect_file for PDF/pptx/docx/image/text
    ├── metadata.py             # infer_folder_description, refresh, write_tree, scan
    ├── tools.py                # ADK tool functions + validate_move callback
    ├── __init__.py
    └── .env                    # GOOGLE_API_KEY (not committed)
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Single source of truth for paths (`SOURCE`, `DEST_ROOT`, `META_SEARCH_ROOTS`), model names, and file-type sets |
| `keywords.py` | Splits filenames on camelCase/`_`/`-`, drops stopwords, returns topic keywords used to make folder descriptions specific |
| `embeddings.py` | Calls `gemini-embedding-001` (3072-dim), computes cosine similarity, builds/loads/saves `~/.smart_organizer_index.json` |
| `inspector.py` | Dispatches to pypdf / python-pptx / python-docx / Gemini vision / raw text read depending on file extension |
| `metadata.py` | Reads and writes `.folder_meta.json`; calls Gemini to generate keyword-dense descriptions with sibling-folder exclusion clauses |
| `tools.py` | Wraps everything into ADK tool functions; `find_file` for semantic log search; `validate_move` path-traversal guard |
| `agent.py` | Defines `root_agent` with model, instruction, tool list, and callback — nothing else |
| `watch_downloads.py` | Watchdog observer → async ADK runner; 503 exponential-backoff retry (5 s / 15 s / 30 s) |

---

## Folder metadata system

Every folder that the agent knows about has a `.folder_meta.json`:

```json
{
  "folder_description": "COA — Computer Organization and Architecture course (semester 5). Topics: InstructionSet, AmdahlLaw, ControlUnit, Memory, Pipelining, DMA. Does NOT contain: AIFA, Ubiquitous Computing, Compilers, GTA.",
  "files": {
    "Module 9.pdf": { "description": "", "size_kb": 270.63 },
    "COA-Module2-InstructionSet.pdf": { "description": "", "size_kb": 1201.98 }
  }
}
```

The description is **keyword-dense by design** — topic terms extracted from filenames are injected verbatim into the Gemini prompt, and sibling folder names force an explicit "Does NOT contain" clause. This makes the embedding vectors for sibling folders (e.g. COA vs Ubiquitous Computing) point in clearly different directions.

The vector index (`~/.smart_organizer_index.json`) stores `{ "path||description": [vector] }`. The cache key includes the description so any edit forces a re-embed while unchanged folders are reused.

---

## Finding files after they've been moved

Every move is appended to `~/.smart_organizer_moves.json`:

```json
[
  {
    "timestamp": "2025-07-10T14:32:01",
    "filename": "Module 9.pptx",
    "dest": "/home/.../semester-5/COA/Module 9.pptx",
    "preview": "Computer Organization and Architecture | IIT Kharagpur | Module 9 | Input-Output Systems | DMA | Pipelining"
  }
]
```

You can query this log by **filename fragment or content description** — the query is embedded and matched semantically against the stored preview text.

### How to query

**ADK web UI** (recommended):
```bash
adk web   # open http://localhost:8000
```
Then ask naturally:
```
where is my pipelining notes file?
find the file about DMA and memory
where did the IIT Kharagpur lecture go?
```

**ADK CLI**:
```bash
adk run smart_organizer
```

**Python directly**:
```python
from smart_organizer.tools import find_file
print(find_file("pipelining DMA"))
```

### How `find_file` works

1. **Filename match** — any record whose filename contains the query substring is always returned (no API call).
2. **Semantic match** — remaining records are ranked by cosine similarity between the embedded query and the embedded content preview stored at move time. Only results with similarity > 0.6 are shown.
3. Returns up to 5 results, newest first.

---

## Setup

### Prerequisites

- Python 3.11+
- A Google AI Studio API key with access to `gemini-2.5-flash` and `gemini-embedding-001`

### 1. Clone and install dependencies

```bash
git clone https://github.com/gnaneshgunda/Smart_organizer_ADK.git
cd Smart_organizer_ADK
pip install google-adk google-genai watchdog python-dotenv pypdf python-pptx python-docx
```

> If you are on a system-managed Python (e.g. Ubuntu 24.04), add `--break-system-packages`.

### 2. Pin opentelemetry (required for ADK 2.16.1)

```bash
pip install \
  opentelemetry-api==1.45.2 \
  opentelemetry-sdk==1.45.2 \
  opentelemetry-semantic-conventions==0.66b2
```

### 3. Add your API key

```bash
echo "GOOGLE_API_KEY=your_key_here" > smart_organizer/.env
echo "GOOGLE_GENAI_USE_ENTERPRISE=0"  >> smart_organizer/.env
```

### 4. Write folder metadata for your directory tree

Run this once to scan your Desktop and Documents, generate keyword-dense descriptions for every folder, and build the embedding index:

```bash
python3 - <<'EOF'
from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path("smart_organizer/.env"))

from smart_organizer.metadata import write_folder_meta_tree
from smart_organizer.embeddings import build_folder_index

# Write metadata for every folder under Desktop and Documents
print(write_folder_meta_tree(str(Path.home() / "Desktop")))
print(write_folder_meta_tree(str(Path.home() / "Documents")))

# Build the vector index
print(build_folder_index())
EOF
```

This will make several Gemini API calls (one per folder, 4 s apart to stay within the 15 RPM free-tier limit). For ~40 folders it takes about 3 minutes.

### 5. Start the watcher

```bash
python3 watch_downloads.py
```

Drop any file into `~/Downloads` and watch it get routed automatically.

---

## Updating the index

Whenever you add new folders or want to refresh descriptions:

```bash
# Regenerate descriptions for a specific subtree (e.g. after adding a new semester)
python3 -c "
from dotenv import load_dotenv; from pathlib import Path
load_dotenv(Path('smart_organizer/.env'))
from smart_organizer.metadata import write_folder_meta_tree
from smart_organizer.embeddings import build_folder_index
print(write_folder_meta_tree(str(Path.home() / 'Desktop/Semesters')))
print(build_folder_index())
"
```

Or ask the running agent directly:

```
write_folder_meta_tree for /home/<user>/Desktop/Semesters, then build_folder_index
```

---

## Configuration

All paths and model names live in `smart_organizer/config.py`:

| Constant | Default | Description |
|---|---|---|
| `SOURCE` | `~/Downloads` | Folder the watcher monitors |
| `DEST_ROOT` | `~/Desktop` | Root under which destinations are validated |
| `META_SEARCH_ROOTS` | `[~/Desktop, ~/Documents]` | Trees scanned for `.folder_meta.json` |
| `FOLDER_INDEX_FILE` | `~/.smart_organizer_index.json` | Vector index cache |
| `MOVE_LOG_FILE` | `~/.smart_organizer_moves.json` | Per-move log used by `find_file` |
| `EMBED_MODEL` | `models/gemini-embedding-001` | Embedding model (3072 dims) |
| `GEN_MODEL` | `gemini-2.5-flash` | Generation model for routing and descriptions |

---

## Supported file types

| Extension | Inspection method |
|---|---|
| `.pdf` | pypdf — first page text |
| `.pptx` / `.ppt` | python-pptx — text from first 5 slides |
| `.docx` / `.doc` | python-docx — first 8 paragraphs |
| `.jpg` / `.jpeg` / `.png` / `.webp` | Gemini vision — one-sentence description |
| `.txt` `.md` `.py` `.js` `.ts` `.csv` `.json` `.yaml` `.html` `.sh` `.log` and more | Raw UTF-8 read — first 600 chars |
| Anything else | Filename + extension notice |

---

## Known constraints

- **Free-tier rate limits**: `gemini-2.5-flash` is capped at 15 RPM. `_infer_folder_description` sleeps 4 s after each call. `gemini-embedding-001` is capped at 1500 RPM — the index builder sleeps 0.1 s between calls.
- **503 transient errors**: `watch_downloads.py` retries up to 3 times with 5 s / 15 s / 30 s backoff.
- **opentelemetry version**: ADK 2.16.1 requires `opentelemetry-api==1.45.2`. Upgrading to 1.46.x breaks `get_logger()`.
- **Index staleness**: The vector index is a file on disk. If you move or rename folders, re-run `build_folder_index()` to refresh it.
- **`find_file` API cost**: each non-filename-matched log entry costs one `embed()` call during search. For large logs (100+ entries) this adds latency. Pre-embedding previews at write time would eliminate this if it becomes a problem.
