# IPF-RNAseq-specificity

Are lung RNA-seq classifiers for idiopathic pulmonary fibrosis (IPF) specific to IPF? Four models (Elastic-Net, linear SVM, random forest, XGBoost) are trained to separate IPF from control and then tested on chronic hypersensitivity pneumonitis (CHP) samples they never saw.

Authors: Arvind Kumar, Bethel Sisay. Capstone for the CBIO 7501 reproducible-science course. Version 1.0.0, MIT license. Report: *Disease Specificity and Performance of RNA Sequencing Machine Learning Models for Idiopathic Pulmonary Fibrosis*.

## Data (public GEO)
Eight cohorts: GSE150910 and GSE175457 (training pool; GSE150910 CHP samples are evaluation only), GSE92592, GSE134692, GSE213001, GSE231693, GSE173355 and GSE52463 (external). GSE199152 is used only to calibrate duplicate detection. Sources are listed in `metadata/sources.yaml`. GSE175457 is published as normalised values, not counts.

## Reproduce
Results are not stored in the repository; they are regenerated.
```bash
curl -fsSL https://pixi.sh/install.sh | bash
pixi install
pixi run reproduce      # downloads GEO data, runs Steps 1-25, writes results/
```
Needs internet access and a few hours' compute in total (Step 25 alone takes about 17 minutes for 200 shuffles). The executed notebook is saved to `results/IPF_project_pipeline_executed.ipynb`; tables, figures and models go to `results/tables`, `results/figures` and `results/models`. `pixi run permutation` is an optional stand-alone repeat of Step 25.

## Layout
`config/config.yaml` parameters - `notebooks/` the analysis (Steps 1-25) - `scripts/` notebook runner and stand-alone permutation script - `metadata/` data sources - `data/raw/` GEO downloads (not committed) - `results/` generated outputs (not committed) - `docs/` summary.

## Caveats
- CHP vs IPF is exploratory: CHP samples in GSE150910 were all sequenced in separate batches.
- Cell-type scores are marker-gene averages, not deconvolution.
- The permutation check uses the 206 GSE150910 IPF and control samples, fixed settings, no donor-grouped folds.
- One CHP sample (chp_40) has no recorded sex; coded female (coding it male changes fold changes negligibly, r >= 0.9995).
- Not yet done: `pixi.lock` (created by the first `pixi install`), tests, and a GitHub Action. `pixi run reproduce` has not been run end to end: Steps 19-25 were tested in a separate session, Steps 1-18 were not re-run here.

Cite via `CITATION.cff`.
