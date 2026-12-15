# Summary

Report: *Disease Specificity and Performance of RNA Sequencing Machine Learning Models for Idiopathic Pulmonary Fibrosis* (Kumar and Sisay).

- Steps 1-18 (notebook): eight GEO cohorts, 779 analysed samples, 11,092 shared genes; four models trained on GSE150910 + GSE175457 and tested internally, on six external cohorts, and on 82 CHP samples never used for fitting.
- Steps 19-25 (notebook, written to `results/tables/`): all-sample differential expression, marker-based cell-type scores, a composition-adjusted model, and a label-permutation null with single-gene baselines (GSE150910 only, fixed settings).

Limits: the permutation check is not donor-grouped; CHP-vs-IPF is confounded with sequencing batch in GSE150910; GSE175457 is distributed as normalised values, not counts.
