# Reproduction

Code for "When Competitive Context Cancels Out: Forced Independence of Irrelevant Alternatives in Neural Market-Share Forecasting".

## Environment

```
./fetch_upstream.sh
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p {benchmark,extension_v2,extension_v3,extension_v4,extension_v5,extension_v6,extension_v7,extension_v8,extension_v9,extension_v10,extension_v11,extension_v12,extension_v13,scalability,specialized_baseline}/{results,logs} extension_v7/diag extension_v9/synthetic {benchmark,extension_v2,extension_v6}/data
```

`fetch_upstream.sh` retrieves the DeepHalo and DirichletRegBoost sources at the commits used in the study.

## Data

Third-party data are not redistributed. They are retrieved from their sources (US Bureau of Transportation Statistics, the bayesm R package and StatCounter) and prepared with:

```
.venv/bin/python benchmark/download_bts.py
.venv/bin/python benchmark/download_bts.py 2026
.venv/bin/python benchmark/prepare_data.py
.venv/bin/python extension_v2/prepare_holdout.py
.venv/bin/python extension_v5/download.py
.venv/bin/python extension_v5/prepare.py
.venv/bin/python extension_v6/prepare.py
.venv/bin/python specialized_baseline/export_data.py
shasum -a 256 -c data/inputs.sha256
```

`data/inputs.sha256` lists the files used in the study. Sources may revise published data; a mismatch means the retrieved files differ from those analysed.

## Experiments

Each stage directory contains its protocol (`PROTOCOL.md`), code, Slurm job script and the aggregated results of the study (`summary.json`). Job scripts expect to be run from this directory; replace the `cd` line with its path.

| Stage | Content | Run | Aggregate |
|---|---|---|---|
| `benchmark` | Orange juice, tuna and aviation panels; earlier comparators | `sbatch benchmark/job_cpu.sh`, `sbatch benchmark/job_gpu.sh` | `python benchmark/summarize.py` |
| `extension_v2` | Aviation 2026 hold-out; earlier comparators | `sbatch extension_v2/job.sh` | `python extension_v2/summarize.py` |
| `extension_v3` | DeepHalo comparators; monitoring policy | `sbatch extension_v3/job.sh` | `python extension_v3/summarize.py` |
| `extension_v4` | Main IIA contrasts; architecture audit; Figure 1 | `sbatch extension_v4/job.sh` | `python extension_v4/summarize.py` |
| `extension_v5` | Mobile vendors | `sbatch extension_v5/job.sh` | `python extension_v5/summarize.py` |
| `extension_v6` | Lagged and known-mix information sets | `sbatch extension_v6/job.sh` | `python extension_v6/summarize.py` |
| `extension_v7` | Strict forecast origins; diagnostics | `sbatch extension_v7/job.sh` | `python extension_v7/summarize.py` |
| `extension_v8` | Synthetic positive control | `sbatch extension_v8/job.sh` | `python extension_v8/summarize.py` |
| `extension_v9` | Ten seeds; capacity and tuning; synthetic control with ten seeds | `sbatch extension_v9/job.sh` | `python extension_v9/summarize.py` |
| `extension_v10` | Eight learning rates and two widths on every panel, ten seeds | `sbatch extension_v10/job.sh` | `python extension_v10/summarize.py` |
| `extension_v11` | The stage 10 grid under strict forecast origins (aviation and vendors) | `sbatch extension_v11/job.sh` | `python extension_v11/summarize.py` |
| `extension_v12` | Vendor forecasts for October 2026 to September 2027, hashed before those months were retrieved | `sbatch extension_v12/job.sh` | `python extension_v12/evaluate.py --raw DIR --through YYYY-MM` |
| `extension_v13` | DeepHalo and Dirichlet boosting with the stage 10 search | `sbatch extension_v13/job.sh`, `sbatch extension_v13/job_dirichlet.sh` | `python extension_v13/summarize.py` |
| `specialized_baseline` | Dirichlet boosting baseline (R) | `sbatch specialized_baseline/setup_r.sh`, `sbatch specialized_baseline/job.sh` | `python specialized_baseline/summarize.py` |
| `scalability` | Permutation cost curves | `sbatch scalability/job.sh` | `python scalability/summarize.py` |

`confirmatory` holds the protocol and code sealed on 22 September 2026 for the July to December 2026 aviation window, which has not been run; its seal is `seal.sha256`.

Sealed files are listed in each `protocol.sha256` and can be checked from the stage directory with `shasum -a 256 -c` (the seals of `extension_v2` and `extension_v3` list paths with a `revision_2026/` prefix: check them from a parent directory where this folder is named `revision_2026`).

## Manuscript

Numbers, tables and figures of the manuscript, from the stage results:

```
cd manuscript
../.venv/bin/python robust_stats.py
../.venv/bin/python build_paper.py
```
