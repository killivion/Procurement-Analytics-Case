# PO Risk Intelligence – Case Study (cavalis, Forward Deployed AI Engineer)

`PLAN.md` is the source of truth for requirements, design decisions (E1…), the work plan (P0…) and open points. Work the next open phase; update its status and the decisions table when a phase ends.

## Deliverables

- `po_risk_scoring.ipynb` is the submitted Colab notebook (`00_getting_started.ipynb` = untouched original template): it must run top to bottom in Colab (data loading, features, preprocessing, training, evaluation).
- A 4–6 slide deck in the master `20251101_CaseStudy_FDE.pptx`, for a ~10 min talk to CFO + CTO, readable stand-alone.

## Project rules

- **Never commit data.** `data/` is gitignored and the repo is public. Reload with `.venv/Scripts/python scripts/load_data.py`.
- **No leakage.** The model scores a PO at creation (`bedat`). Features may only use EKKO, EKPO, LFA1 and the history of *earlier* POs/events. Event comments of the target PO are never features. Supplier history is computed time-correctly (only events before `bedat`).
- **Time-based split** on `bedat`. Every choice (label threshold, features, model, threshold) is made on train/validation; the test period is for reporting only.
- **Numbers on slides come from the notebook.** Write key results to `results/*.csv` (or `.json`); slides, PLAN.md and NOTES.md cite those files. Never type a number into a slide that the notebook didn't produce.
- **Assumptions are labelled** as assumptions everywhere (business case costs, `price` = unit price, `risk_score` origin).
- Figures for slides go to `figures/` as PNG (300 dpi, readable at slide size). Use the `dataviz` skill before writing chart code; use the master's colour scheme (slide 6 of the master).
- Slides: build with python-pptx from the master into `presentation/`, render a PDF/PNG preview with `soffice --headless --convert-to pdf` where LibreOffice is available. The user edits the final deck in PowerPoint (web) or LibreOffice Impress, without a subscription.
- **Notebook workflow:** edit cell sources in `notebook_src/*.py` (`# %%` percent format), then `.venv/Scripts/python scripts/build_notebook.py` and run `.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace po_risk_scoring.ipynb`. Never hand-edit generated cells (metadata `generated`) in the .ipynb.
- Keep the notebook Colab-compatible: `!pip install` at the top for anything not in Colab, no local paths outside the repo, no secrets.
- Work on `main`. Commit after every meaningful development step (not only per phase), each with a descriptive message, so progress is visible and every step can be reverted. Never push without asking the user first.

## Local setup

- Python 3.13 venv in `.venv/` (gitignored); packages in `requirements.txt`. Always run Python via `.venv/Scripts/python`.
- Fresh install: `python -m venv .venv`, then `.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `.venv/Scripts/python -m pip install -r requirements.txt`.
- Data: `.venv/Scripts/python scripts/load_data.py` (writes to `data/`).
- New packages go into `requirements.txt` and, if missing in Colab, into the notebook's `!pip install` cell.

## Private logbook

- `LOGBOOK.md` (English, gitignored, never pushed) is the user's personal project overview: current status, how the pipeline is built, and a dated decision log (what, why, alternatives, evidence/figure). Update it at the end of every phase and whenever a decision (E1…) changes status. It links figures in `figures/`.

## Communication

- Reply in the user's language (usually English, sometimes German), short, answer first. Code, notebook and comments in English.
- Main setup: local clone on the user's PC with Claude Code in VS Code; GitHub is backup and sync. A cloud session is used only from the phone. Never work in both at once: `git pull` before starting; when stopping, commit and ask the user whether to push.
- Results the user should look at: save as files in the repo (figures/, presentation/) and name the path.

## Context budget

- Delegate output-heavy data probes to a script that prints only the needed numbers.
- Read narrowly; edit in place; one command or one script per shell call.
