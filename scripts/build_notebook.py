"""Insert the cell sources from notebook_src/*.py (percent format) into po_risk_scoring.ipynb.

Idempotent: cells generated earlier (metadata.generated) are removed and re-inserted after their anchors.
Usage: python scripts/build_notebook.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "po_risk_scoring.ipynb"
# (source files, tag, text that identifies the anchor cell; generated cells go right after it;
#  anchor None = append at the end of the notebook, in this order)
SECTIONS = [
    (["intro_cells.py"], "intro", "# AI Procurement Case Study"),
    (["eda_cells.py"], "eda", "## 1 – Data & Process Understanding"),
    (["label_cells.py"], "label", "## 2 – Build a Purchase Order Level Dataset"),
    (["text_cells.py"], "text", "## 3 – NLP on Procurement Texts"),
    (["signal_cells.py", "model_cells.py"], "model", "## 4 – Train a Machine Learning Model"),
    (["eval_cells.py"], "eval", "## 5 – Evaluation & Business Interpretation"),
    (["next_steps_cells.py"], "next_steps", None),
    (["appendix_cells.py"], "appendix", None),
]
# tasks whose placeholder code cell ("# TODO ...") is replaced by generated cells
REPLACE_TODO = ["## 2 –", "## 3 –", "## 4 –", "## 5 –"]
# template code cells replaced by generated cells (identified by a text they contain)
DROP_TEMPLATE = ["# TODO: add your own exploration code"]  # Task 1 .info() dump -> schema table in 1.2


# edits of the template cells (idempotent: applied only while the old text is present)
TEMPLATE_EDITS = [
    ("cav-fg/Case-Study-FDE/blob/main/00_getting_started.ipynb", "killivion/Procurement-Analytics-Case/blob/main/po_risk_scoring.ipynb"),
    (" (Skeleton Notebook)", ""),
    ("This notebook is the starting point for the AI Procurement Case Study.\n\nYou will:",
     "**Case brief.** Using SAP-style procurement data, the case asks to:"),
    ("pandas requests matplotlib seaborn scikit-learn --quiet", "pandas requests matplotlib seaborn scikit-learn scipy sentence-transformers --quiet"),
    ("from sklearn.model_selection import train_test_split\n",
     "from sklearn.model_selection import train_test_split  # not used: the split is by time (2.0)\n"),
]
TEMPLATE_DROP_LINES = ["> **Important:**", "> It contains the structure", "> Feel free to at Markdowns", "> You will send this notebook"]
TASK_HEADINGS = {f"## Task {i} – ": f"## {i} – " for i in range(1, 6)}


def edit_template(cell: dict) -> dict:
    src = "".join(cell["source"])
    for old, new in TEMPLATE_EDITS:
        src = src.replace(old, new)
    src = "".join(l for l in src.splitlines(keepends=True) if not any(l.startswith(d) for d in TEMPLATE_DROP_LINES))
    for old, new in TASK_HEADINGS.items():
        if src.startswith(old):  # task brief: number like the other sections, sub-headings as bold text
            lines = src.splitlines(keepends=True)
            body = "".join(re.sub(r"^### (?:\d\.\d )?(.+?)\s*$", r"**\1**\n", l) for l in lines[1:])
            src = lines[0].replace(old, new) + "\n*Task brief from the case:*\n" + body
    # brief sub-headings without numbers, so they do not clash with the analysis sections
    src = re.sub(r"^\*\*\d\.\d (.+?)\*\*\s*$", r"**\1**", src, flags=re.M)
    cell["source"] = src.rstrip("\n").splitlines(keepends=True)
    return cell


def parse_cells(path: Path, tag: str) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    chunks = re.split(r"^# %%(.*)$", text, flags=re.M)
    cells = []
    for header, body in zip(chunks[1::2], chunks[2::2]):
        body = body.strip("\n")
        meta = {"generated": tag}
        if "[markdown]" in header:
            src = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
            cells.append({"cell_type": "markdown", "metadata": meta, "source": src.splitlines(keepends=True)})
        else:
            cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                          "source": body.splitlines(keepends=True)})
    return cells


def main():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = [edit_template(c) for c in nb["cells"] if "generated" not in c.get("metadata", {})]
    # drop the placeholder code cells of tasks whose TODO is replaced by generated cells
    for task in REPLACE_TODO:
        i = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and task in "".join(c["source"]))
        nxt = cells[i + 1] if i + 1 < len(cells) else None
        if nxt and nxt["cell_type"] == "code" and "".join(nxt["source"]).strip().startswith("# TODO"):
            del cells[i + 1]
    cells = [c for c in cells if not any(t in "".join(c["source"]) for t in DROP_TEMPLATE)]
    for fnames, tag, anchor in SECTIONS:
        if anchor is None:
            cells += [cell for f in fnames for cell in parse_cells(ROOT / "notebook_src" / f, tag)]
            continue
        idx = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and anchor in "".join(c["source"]))
        new = [cell for f in fnames for cell in parse_cells(ROOT / "notebook_src" / f, tag)]
        cells[idx + 1:idx + 1] = new
    nb["cells"] = cells
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{NB.name}: {len(cells)} cells")


if __name__ == "__main__":
    main()
