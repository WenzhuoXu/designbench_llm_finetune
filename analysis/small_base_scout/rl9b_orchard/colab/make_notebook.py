#!/usr/bin/env python3
"""colab_side.py -> a readable notebook: one code cell per "# %% [CELL n] ..." section, in order, plus a title cell.
The code cells joined in order are byte-identical to colab_side.py (checked here), so "Run all" runs exactly the file.
  python3 make_notebook.py colab_side.py <out.ipynb> <commit>"""
import hashlib, json, re, sys

src_path, out_path, commit = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path, encoding="utf-8").read()
parts = re.split(r"(?m)^(?=# %% \[CELL \d+\])", src)
parts = [p for p in parts if p]
assert "".join(parts) == src and all(p.startswith("# %% [CELL") for p in parts), "cell split does not cover the file"
sha = hashlib.sha1(src.encode()).hexdigest()
title = ("# dopt 9B train-pool episodes on Colab\n\n"
         "Source: `analysis/small_base_scout/rl9b_orchard/colab/colab_side.py`, branch `claude/upbeat-bassi-bb4a89`, "
         "commit `%s`, file sha1 `%s`. The code cells below are that file, cut at its `# %%%% [CELL n]` lines.\n\n"
         "Run with **Runtime > Run all**. Cell 4 prints the tunnel URL and a one-time pairing code and then keeps running; "
         "the runtime deletes itself when trace asks for it or when it is idle (rules in cell 1). "
         "No key or other secret is in this notebook or its output." % (commit, sha))


def lines(s):
    ls = s.splitlines(keepends=True)
    return ls


cells = [{"cell_type": "markdown", "metadata": {}, "source": lines(title)}]
for p in parts:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines(p)})
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
back = "".join("".join(c["source"]) for c in cells[1:])
assert back == src
print("%s: %d code cells, colab_side.py sha1 %s" % (out_path, len(parts), sha))
