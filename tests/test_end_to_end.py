"""Run tests/end_to_end_tsukuba.ipynb (every step of the workflow on the Tsukuba sample) and its checks.

The code cells run in this Python process with a non-interactive figure backend, so no Jupyter kernel is needed.
HB_NPERM lowers the number of shuffles and resamples to keep the test short; HB_OUT sends the step files to a
temporary folder."""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NB = Path(__file__).with_name("end_to_end_tsukuba.ipynb")


def test_end_to_end_notebook(monkeypatch, tmp_path):
    monkeypatch.chdir(NB.parent)
    monkeypatch.setenv("HB_OUT", str(tmp_path))                  # the notebook writes its step files here
    monkeypatch.setenv("HB_NPERM", os.environ.get("HB_NPERM", "50"))
    cells = [c for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    for c in cells:
        exec(compile("".join(c["source"]), str(NB), "exec"), ns)   # the last cell holds the asserts
        plt.close("all")
    assert len(list(tmp_path.glob("0*_*.csv"))) == 22             # every step wrote its files
    assert len(list((tmp_path / "figures").glob("*.png"))) == 9      # and its figure
