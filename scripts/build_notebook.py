"""Insert the cell sources from notebook_src/*.py (percent format) into 00_getting_started.ipynb.

Idempotent: cells generated earlier (metadata.generated) are removed and re-inserted after their anchors.
Usage: python scripts/build_notebook.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "00_getting_started.ipynb"
# (source files, tag, text that identifies the anchor cell; generated cells go right after it)
SECTIONS = [
    (["eda_cells.py"], "eda", "# TODO: add your own exploration code"),
    (["label_cells.py", "signal_cells.py"], "label", "### 2.1 Define a Risk Label"),
    (["text_cells.py"], "text", "## Task 3 – NLP on Procurement Texts"),
    (["model_cells.py"], "model", "## Task 4 – Train a Machine Learning Model"),
    (["eval_cells.py"], "eval", "## Task 5 – Evaluation & Business Interpretation"),
]
# tasks whose placeholder code cell ("# TODO ...") is replaced by generated cells
REPLACE_TODO = ["## Task 2", "## Task 3", "## Task 4", "## Task 5"]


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
    cells = [c for c in nb["cells"] if "generated" not in c.get("metadata", {})]
    # drop the placeholder code cells of tasks whose TODO is replaced by generated cells
    for task in REPLACE_TODO:
        i = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and task in "".join(c["source"]))
        nxt = cells[i + 1] if i + 1 < len(cells) else None
        if nxt and nxt["cell_type"] == "code" and "".join(nxt["source"]).strip().startswith("# TODO"):
            del cells[i + 1]
    for fnames, tag, anchor in SECTIONS:
        idx = next(i for i, c in enumerate(cells) if anchor in "".join(c["source"]))
        new = [cell for f in fnames for cell in parse_cells(ROOT / "notebook_src" / f, tag)]
        cells[idx + 1:idx + 1] = new
    nb["cells"] = cells
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{NB.name}: {len(cells)} cells")


if __name__ == "__main__":
    main()
