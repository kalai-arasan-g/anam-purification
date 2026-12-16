"""Join the code cells of the authors' beMTPL97 notebook into one file.

The real-data scripts execute fixed line ranges of this file (the authors' model-building
functions), so the format must stay exactly as produced here.
Usage: python extract_anam_code.py <notebook.ipynb> <output.py>
"""
import json, sys

nb = json.load(open(sys.argv[1]))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
open(sys.argv[2], "w").write("\n# ======== CELL ========\n".join(cells))
