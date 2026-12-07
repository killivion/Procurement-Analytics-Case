# PO Risk Scoring – AI Procurement Case Study

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/killivion/Procurement-Analytics-Case/blob/main/po_risk_scoring.ipynb)

Predicts, at the moment a purchase order is created, whether it will run into a serious problem
(late delivery, quality issue, unresponsive supplier), and turns the score into a capacity-limited
weekly check list valued in €.

**Start here: [`po_risk_scoring.ipynb`](po_risk_scoring.ipynb)** – the submitted notebook. It opens
with an executive summary, runs top to bottom in Colab (data are loaded from the case's Supabase
database) and covers data understanding, label, NLP, modelling, evaluation, business
interpretation and next steps.

## Repository structure

| Path | Content |
|---|---|
| `po_risk_scoring.ipynb` | The solution notebook (executed, with all outputs) |
| `po_risk_deck.pptx` | Slide deck for the CFO and CTO (4 content slides plus title, agenda, closing and 3 hidden extra slides) |
| `TASK.md` | The case description as provided |
| `figures/` | Figures written by the notebook |
| `results/` | Key numbers written by the notebook (CSV/JSON) |
| `notebook_src/` | Source of the notebook's analysis cells (`# %%` percent format) |
| `scripts/build_notebook.py` | Inserts `notebook_src/` into the notebook |
| `scripts/load_data.py` | Optional local copy of the Supabase tables (to `data/`, not committed) |
| `requirements.txt` | Packages for a local run (Colab installs what it lacks in the first cell) |

## Running locally

```
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/build_notebook.py        # only after editing notebook_src/
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace po_risk_scoring.ipynb
```

All € figures rest on assumptions that are labelled as such in the notebook (A1–A14, section 4.6).
