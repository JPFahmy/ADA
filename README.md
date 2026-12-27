# Recent gaming and attention: an analysis of Open Play

Does the time adults spent playing video games in the two weeks before an attention test relate to how well they
did on it? This project uses logged play (Steam, Xbox, Nintendo) and a Simon task from the Open Play data set,
compares prediction models and estimates the association with linear regression, then looks at habitual play,
player profiles and changes within the same person.

Author: Jean-Paul Fahmy

*Code written with the help of Claude Code. Analysis choices and review by the author.*

Paper: `paper.pdf` · Video: [recording (14 min)](https://drive.google.com/file/d/1lTasZJ94ujkzFdR8uXWgcon4ykhO7LKp/view?usp=sharing)

## Requirements
- **Python 3.12 is required.** The pinned SciPy (1.18.1) does not install on Python 3.11.
- About 1 GB of free disk space (the 200 MB archive, the extracted data and the environment) and an internet
  connection for the first run. 4 GB of memory is enough (the measured peak is about 1.4 GB).

```bash
git clone https://github.com/JPFahmy/ADA.git
cd ADA
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
If Python 3.12 is not installed, conda can provide it:
`conda create -n ada python=3.12 && conda activate ada`, then `pip install -r requirements.txt`.

## Running
From the repository root, one command runs every notebook in order, each in a fresh kernel:
```bash
bash run_all.sh
```
It takes 5 to 7 minutes in total, download included (276 s and 383 s in two runs on Nuvolos with one CPU core). The notebooks
can also be opened and run one by one in Jupyter, in this order:

| Notebook (`code/`) | What it does |
|---|---|
| `01_get_data.ipynb` | Downloads Open Play v1.3.0 from Zenodo (about 200 MB), checks its MD5 and the published counts, extracts the files used. Skips the download if a verified copy is already in `data/raw/`. |
| `02_clean.ipynb` | Coverage audit, then cleaning: play time in the 14 days before each test, play status, genre shares, controls. Writes `data/clean/`. |
| `03_model.ipynb` | Main analysis: prediction models compared with grouped cross-validation, and linear regression with clustered errors. |
| `03b_play_measures.ipynb` | Habitual play (exploratory), within-person analysis, logged versus self-reported play. |
| `03c_profiles.ipynb` | Player profiles by k-means, their stability and attention by profile. |
| `03d_robustness.ipynb` | Robustness checks of the main regression. |
| `04_figures.ipynb` | Builds the paper's tables and figures from the saved results. |

Shared paths, constants and functions are in `code/helpers.py`. All random steps use the seed 42.

## Output
- `figures/results/`: every result table as CSV (aggregates only, full precision).
- `figures/paper/`: the paper's tables (`tab_*.tex`, LaTeX `tabular` bodies) and figures (`fig_*.pdf`).
- `paper/`: the LaTeX source of the paper, compiled on Overleaf with the SIAM template.

These files are in the repository, so a run can be checked against them. After `bash run_all.sh`,
```bash
git diff --stat -- 'figures/paper/*.tex'
```
should print nothing: the paper's tables are identical to the byte. The CSV files can differ in the last decimals
(rounding differs between machines), and the PDF files store their creation date, so both show as changed.
In `model_settings.csv`, one fold of the random forest may choose a depth of `None` instead of `8`: in that fold
both settings give the same trees, and rounding decides the tie. The paper's table lists both values.

## Data
Open Play, version 1.3.0, by Nick Ballou, Tamás A. Földes, Matti Vuorre, Thomas Hakman, Kristoffer Magnusson and
Andrew K. Przybylski. Zenodo, DOI [10.5281/zenodo.23419571](https://doi.org/10.5281/zenodo.23419571).
Released under CC0 1.0, with an additional condition: do not attempt to re-identify participants.

The data are not in this repository: the archive (about 200 MB) is above GitHub's 100 MB limit per file.
`01_get_data.ipynb` downloads and verifies it into `data/`, which git ignores. Only aggregate results are saved
in `figures/`.
