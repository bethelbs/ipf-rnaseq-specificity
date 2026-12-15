"""Execute the analysis notebook from the repository root and save the executed copy
to results/IPF_project_pipeline_executed.ipynb (the tracked notebook stays output-free)."""
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "IPF_project_pipeline.ipynb"
DST = ROOT / "results" / "IPF_project_pipeline_executed.ipynb"

nb = nbformat.read(SRC, as_version=4)
# run with the repository root as working directory, so data/raw and results/ resolve
ExecutePreprocessor(timeout=-1, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
DST.parent.mkdir(exist_ok=True)
nbformat.write(nb, DST)
print("wrote", DST)
