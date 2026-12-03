"""Run the toy notebooks (examples/) and check them.

Each toy notebook sets what a function *should* give next to what the package *gives*, and stops with an
AssertionError if a value differs. This test executes the seven notebooks, so a failure here means that a package
value differs. It also checks that every public function of the analysis modules appears in some toy notebook.

    .venv/bin/python -m pytest tests/test_toy.py -q        # about 1 min
"""
import inspect
import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

TOY = Path(__file__).resolve().parents[1] / "examples"
pytestmark = pytest.mark.skipif(not (TOY / "data").is_dir(),
                                reason="toy data missing: run examples/make_toy_data.py first")
NOTEBOOKS = ["01_hazards", "02_baskets", "03_cooccurrence", "04_anticipation", "05_across_locations",
             "06_evaluation", "07_data_readers"]
# needs the internet, or an internal helper exercised through its caller
INDIRECT = {"io_jma.fetch_station", "io_jma.list_kansho", "io_jma._safe_month", "io_jma.fetch_station_cached",
            "io_jma.fetch_kansho", "anticipation.NextDayModel._F", "hazards.Thresholds.lower",
            # internal name helper, legacy compatibility switch, and the climatology/persistence rankings that the
            # paper notebooks pass to onset_recall_curves (checked in paper/3_tsukuba.ipynb, block 05_01)
            "hazards._names", "hazards.use_legacy_names", "evaluate.onset_baselines"}


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_toy_notebook_runs_and_all_values_agree(name):
    nb = nbformat.read(TOY / f"{name}.ipynb", as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="hazardbasket", resources={"metadata": {"path": str(TOY)}}).execute()


def _public_functions():
    from hazardbasket import anticipation, baskets, cooccurrence, evaluate, hazards, io_jma, prepare, spatial
    funcs = []
    for mname, mod in [("prepare", prepare), ("hazards", hazards), ("baskets", baskets), ("cooccurrence", cooccurrence),
                       ("anticipation", anticipation), ("spatial", spatial), ("evaluate", evaluate), ("io_jma", io_jma)]:
        for name, obj in inspect.getmembers(mod):
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            if inspect.isfunction(obj):
                funcs.append(f"{mname}.{name}")
            elif inspect.isclass(obj):
                funcs += [f"{mname}.{name}.{m}" for m, f in vars(obj).items()
                          if inspect.isfunction(f) and not m.startswith("__")] or [f"{mname}.{name}"]
    return funcs


def test_every_function_appears_in_a_toy_notebook():
    code = "\n".join("".join(c["source"]) for n in NOTEBOOKS
                     for c in json.loads((TOY / f"{n}.ipynb").read_text())["cells"] if c["cell_type"] == "code")
    missing = [f for f in _public_functions() if f not in INDIRECT
               and f"{f.split('.')[-1]}(" not in code and f".{f.split('.')[-1]}" not in code]
    assert not missing, f"functions never used in the toy notebooks: {missing}"
