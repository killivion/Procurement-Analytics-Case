# PO Risk Intelligence – Case Study (cavalis, Forward Deployed AI Engineer)

`PLAN.md` is the source of truth for requirements, design decisions (E1…), the work plan (P0…) and open points. Work the next open phase; update its status and the decisions table when a phase ends.

## Deliverables

- `00_getting_started.ipynb` becomes the submitted Colab notebook: it must run top to bottom in Colab (data loading, features, preprocessing, training, evaluation).
- A 4–6 slide deck in the master `20251101_CaseStudy_FDE.pptx`, for a ~10 min talk to CFO + CTO, readable stand-alone.

## Project rules

- **Never commit data.** `data/` is gitignored and the repo is public. Reload with `python scripts/load_data.py`.
- **No leakage.** The model scores a PO at creation (`bedat`). Features may only use EKKO, EKPO, LFA1 and the history of *earlier* POs/events. Event comments of the target PO are never features. Supplier history is computed time-correctly (only events before `bedat`).
- **Time-based split** on `bedat`. Every choice (label threshold, features, model, threshold) is made on train/validation; the test period is for reporting only.
- **Numbers on slides come from the notebook.** Write key results to `results/*.csv` (or `.json`); slides, PLAN.md and NOTES.md cite those files. Never type a number into a slide that the notebook didn't produce.
- **Assumptions are labelled** as assumptions everywhere (business case costs, `price` = unit price, `risk_score` origin).
- Figures for slides go to `figures/` as PNG (300 dpi, readable at slide size). Use the `dataviz` skill before writing chart code; use the master's colour scheme (slide 6 of the master).
- Slides: build with python-pptx from the master into `presentation/`, render a PDF/PNG preview with `soffice --headless --convert-to pdf` where LibreOffice is available. The user edits the final deck in PowerPoint (web) or LibreOffice Impress, without a subscription.
- Keep the notebook Colab-compatible: `!pip install` at the top for anything not in Colab, no local paths outside the repo, no secrets.
- Commit and push to the session branch at the end of each phase.

## Communication

- The user writes German: chat in German, short, answer first. Code, notebook and comments in English.
- Main setup: local clone on the user's PC with Claude Code in VS Code; GitHub is backup and sync. A cloud session is used only from the phone. Never work in both at once: `git pull` before starting, commit + push when stopping.
- Results the user should look at: save as files in the repo (figures/, presentation/) and name the path.

## Context budget

- Delegate output-heavy data probes to a script that prints only the needed numbers.
- Read narrowly; edit in place; one command or one script per shell call.
