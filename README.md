# Predicting DHFR variant fitness

[Read the executed notebook](DHFR.ipynb)

Can a model learn from variants of some DHFR homologs and predict the lab scores of variants of a different one? Variants of the **same homolog** are variants assigned to the same reference DHFR sequence. We keep them together when we split the data. We use the **no-trimethoprim** comparison from the published assay.

Across 767 held-out homologs, ridge achieved a mean absolute error of **1.201** using simple features, **1.141** when adding an ESM‑2 35M homolog embedding, and **1.144** when adding a variant embedding instead. Encoding the variant showed no clear advantage over encoding the homolog, and average within-homolog rank correlation remained near zero.

The notebook shows how the train/test split works (section 1), prediction error and ranking (section 4), and how results change with the protein model and split (section 5). Tables compare ridge with a small neural network (section 6) and homolog with variant embeddings (section 7). All results are embedded, so you can read them on GitHub without running any code.

Sources: [DHFR measurements](https://doi.org/10.1126/sciadv.adw9178), [ESM‑2](https://doi.org/10.1126/science.ade2574), [CARP](https://doi.org/10.1016/j.cels.2024.01.008), and [FLIP2, a related evaluation on other datasets](https://proceedings.mlr.press/v306/didi26a.html).

## Reproduce the results

Tested on Linux with Python 3.11 and a CPU. The download step requires Bash and curl. On Windows, use WSL. From the project root:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt jupyterlab
python -m unittest discover -s tests
jupyter lab DHFR.ipynb
```

Select the Python kernel from that environment and choose **Run All**. The notebook calls scripts in `experiment/` to download the [data](https://doi.org/10.6084/m9.figshare.30470525.v1) and model weights, prepare the cohort, compute sequence representations, and evaluate the predictors. Intermediate data and representations are cached in `work/`. To resume after an interruption, use the same directory. Set `DHFR_WORK` to use a different cache. The result tables and paper-ready PNG figures are written to `rerun/`.

`mlp_settings_by_fold.csv` records the MLP settings selected without the outer test data. `mlp_paired_comparisons.csv` and `ablation_comparisons.csv` record paired MAE and rank-correlation differences with 95% bootstrap intervals.
