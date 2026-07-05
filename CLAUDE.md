# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A structured PyTorch + LLM systems engineering curriculum built as a Jupyter Book. Contains 63 lesson modules across 7 progressive tracks, each with a `lesson.ipynb` notebook and `README.md`. The curriculum is designed around "Flow State" learning — strict sequential dependencies, small incremental steps, and immediate feedback.

## Key Commands

```bash
# Environment setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r env/requirements.txt

# Generate all 63 lesson directories, notebooks, and chapter READMEs
python build_curriculum.py

# Build the Jupyter Book site
jupyter-book build .
# Output: _build/html/index.html

# Content generation pipeline (requires GEMINI_API_KEY)
python pipeline.py --parse    # Parse DIRECTORY_STRUCTURE.md → manifest.yaml
python pipeline.py --run      # Run Gemini API to generate README content

# Single lesson generation (requires GEMINI_API_KEY)
python generate_curriculum.py '<path>' '<topic>'
```

## Architecture

### Curriculum Tracks (sequential, each depends on the prior)
- `1-pytorch-core/` → `2-llm/` → `3-ecosystem/` → `4-scaling/` → `5-serving/` → `6-moe/`
- `7-projects/` — hands-on projects that map 1:1 to the concept tracks above

Each track has 9 numbered subdirectories (`01-` through `09-`). Each subdirectory contains a `README.md` (Jupyter Book chapter page) and `lesson.ipynb` (interactive notebook).

### Build System
- **`build_curriculum.py`**: Generates all 63 lesson directories, `lesson.ipynb` notebooks, `README.md` files, Jupyter Book configs (`_toc.yml`, `_config.yml`), and `env/requirements.txt`. Uses hardcoded `BASE_DIR` path. The `LESSONS` dict has detailed content for a few lessons; others use `generate_default_lesson_content()` templates.
- **`pipeline.py`**: Batch content generation via Gemini API. Parses `DIRECTORY_STRUCTURE.md` into `manifest.yaml`, then iterates tasks with checkpoint/resume (status in YAML). Uses `flow_safe_prompt.md` as the prompt template with `{{TARGET_PATH}}` and `{{TARGET_TOPIC}}` placeholders.
- **`manifest.yaml`**: Task manifest tracking 63 lessons with id/path/topic/status fields. Status values: `pending`, `completed`, `failed`.

### Jupyter Book
- `_config.yml`: Book config. Notebook execution is set to `'off'` (no auto-execution during build).
- `_toc.yml`: Table of contents. Root page is `PREFACE.md`. Each chapter points to `{track}/{lesson}/README`.
- `PREFACE.md`: Landing page explaining the pedagogical design.

## Notebook Conventions

Every `lesson.ipynb` follows this fixed cell order:
1. Environment check (Python/PyTorch/CUDA version print)
2. Theory (markdown)
3. Example code
4. Sanity check (`.shape`, `.dtype`, statistics)
5. Challenge description (markdown)
6. Challenge code (with `# TODO` blanks)
7. Solution guide (markdown, appendix)
8. Solution verification code (with assertions)
9. Resource cleanup (gc + CUDA cache clear)

## Important Constraints

- **`_legacy_backup/`** — ignore completely; old artifacts not part of the current system.
- **`_autogen/`** — auto-generated content directory.
- Notebooks must not introduce more than one new concept per code cell.
- The track ordering (1→2→3→4→5→6) is intentional and must be preserved. Within `2-llm/`, finetuning (`03-05`) deliberately precedes pretraining (`06-07`).
- `build_curriculum.py` has a hardcoded `BASE_DIR` — update it if the repo is moved.
- Content language is primarily Korean (한국어) for theory and comments; code is in English.
