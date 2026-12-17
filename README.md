# Circadian palatable-fluid preference

Data and code for *Palatable fluid preference in mice varies with the daily organization of drinking* (under submission).

## Data license and citation

The [data and numerical results](data/LICENSE.md) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing or adapting them, credit the authors, link to the license and indicate any changes. Please cite the dataset in publications that use it.

> Truong VH, Rahim AR, Myung J (2026). *Palatable fluid preference in mice varies with the daily organization of drinking* [dataset]. [GitHub](https://github.com/vuonghtruong/Circadian_SPT_RL_reproducibility).

## Contents

- `data/analysis_bins.csv`: combined empirical dataset.
- `data/data_dictionary.md`: variable definitions and units.
- `results/`: fitted parameters and numerical results.
- `code/`: analysis, model-fitting and figure-generation scripts.
- `figures/` and `tables/`: manuscript figures and tables.

## Reproduce

Use Python 3.12 and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Regenerate figures and tables using the saved fitted parameters:

```bash
python reproduce.py
```

Run `python reproduce.py statistics` to recompute the statistical results from the combined data and saved fits. Use `python reproduce.py lag` for the Fig 2F correlations and paired comparisons with zero lag at each intake cutoff. Results are written under `recomputed/`.

Refit from the combined dataset and check agreement with the saved parameters:

```bash
python reproduce.py refit-check --workers 4 --output recomputed_fit_check
```

The output directory must be new. To verify the supplied data and saved results without refitting:

```bash
python reproduce.py verify
```
