# MTDS-GNN-RL: Minimum Total Dominating Set with Exact, Greedy and GNN + Reinforcement Learning Methods

This repository contains the code, trained models, raw results and analysis scripts for the paper
**GitHub Repository:** https://github.com/vaishnavi242002/mtds-gnn-rl
> **Learning to solve the minimum total dominating set problem with GNN and reinforcement learning: a comparison with exact and greedy methods**
> Vaishnavi, Vikash Tripathi, Mirza Galib
> School of Mathematical and Statistical Sciences, Indian Institute of Technology Mandi, India

A total dominating set (TDS) of a graph $G=(V,E)$ is a set $D \subseteq V$ such that every vertex, including every vertex of $D$, has a neighbour in $D$. The minimum total dominating set (MTDS) problem asks for the smallest such set and is NP-hard.

We compare three approaches on a common benchmark of eight graph families with 105 to 50,170 vertices:

| Method | Description |
|---|---|
| **Exact** | ILP with optimality-preserving reductions (support forcing, column/row domination), component decomposition, HiGHS MILP solver, plus a certified LP lower bound |
| **Greedy (+ILS)** | Max-gain greedy with redundancy elimination, optionally followed by ruin-and-recreate iterated local search |
| **GNN-RL (+ILS)** | Message-passing GNN (4 layers, 858,242 parameters) trained by Double Dueling DQN with prioritised 3-step replay; conflict-free batched decoding; optionally followed by the same ILS |

## Main results

| Comparison (90 distinct graphs, n ≤ 5,038; mean ± sd over 3 training seeds) | Ratio | Wins / ties / losses (seed 0) |
|---|---|---|
| GNN-RL vs Greedy | 0.949 ± 0.002 | 67 / 8 / 15 |
| GNN-RL+ILS [5 s] vs Greedy+ILS [5 s] | 0.9925 ± 0.0004 | 49 / 31 / 10 |
| GNN-RL+ILS [5 s] vs Greedy+ILS [15 s] (equal time) | 0.9972 ± 0.0004 | 33 / 35 / 22 |

- On 24 instances with proven optima, both GNN-RL+ILS and Greedy+ILS are within 1% of the optimum.
- On 54 distinct large graphs (10k–50k vertices), GNN-RL beats greedy by 2.9%. At equal time, GNN-RL+ILS and Greedy+ILS are statistically tied (29 / 0 / 25, p = 0.22).

See the paper for full details and limitations.

## Repository structure

```
mtds-gnn-rl/
├── mtds_gnn_rl_final.py        # complete implementation (exact, greedy, ILS, GNN-RL training/evaluation, self-tests)
├── checkpoints/                # trained policies used in the paper (+ SHA256SUMS.txt)
│   ├── seed0.pt                #   main policy (seed 0)         — validation ratio 0.9407
│   ├── seed42.pt               #   independent policy (seed 42)  — 0.9418
│   ├── seed123.pt              #   independent policy (seed 123) — 0.9409
│   └── seed0_no_shaping.pt     #   reward-shaping ablation (λ = 0) — 0.9445

├── results/                          # Experimental results and raw output
    ├── main_seed0_equaltime_ils15/  # Main benchmark with 15-second ILS budget                          
│   ├── main_seed0/                  # Main benchmark results using training seed 0
│   ├── main_seed42/                 # Main benchmark results using training seed 42
│   ├── main_seed123/                # Main benchmark results using training seed 123
│   ├── main_seed0_no_shaping/       # Main benchmark without reward shaping
│   ├── main_seed42_retrain/         # Repeated training and evaluation with seed 42
│   ├── large_seed0/                 # Large-graph benchmark (10k–50k vertices)
│   ├── large_equaltime_10k/         # Large-graph equal-time experiment (10k)
│   ├── large_equaltime_20k/         # Large-graph equal-time experiment (20k)
│   ├── large_equaltime_50k/         # Large-graph equal-time experiment (50k)
│   └── training/                    # Training logs and related experiment outputs
│       ├── seed0/
│       ├── seed42/
│       ├── seed123/
│       ├── seed0_no_shaping/
│       └── seed42_retrain/
                    # raw outputs of every run reported in the paper 
analysis/
├── ablation_decoding.py
├── analyse.py
├── equaltime.py
├── large.py
├── large_equaltime.py
├── multiseed.py
├── multiseed_tables.py
├── paper_figures.py
├── paper_tables.py
└── run_all.sh
├── scripts/
│   └── reproduce_experiments.sh  # the exact commands of all experiments
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

Python ≥ 3.10 is required. A CUDA GPU is needed for training (we used 2 × NVIDIA Tesla T4 on Kaggle). Evaluation also runs on a CPU, but it is slower.

```bash
git clone https://github.com/vaishnavi242002/mtds-gnn-rl.git
cd mtds-gnn-rl
pip install -r requirements.txt
```

The exact solver uses HiGHS through SciPy (`scipy>=1.9`). OR-Tools CP-SAT and PuLP/CBC are used automatically if they are installed.

## Quick start

```bash
# 1. correctness self-tests (feasibility, reductions, exact solver vs brute force, ...)
python mtds_gnn_rl_final.py --selftest

# 2. solve your own graph (edge list "u v" per line, or DIMACS .col) with all methods
python mtds_gnn_rl_final.py --no-train --load checkpoints/seed0.pt --graph-file my_graph.txt --outdir out_single

# 3. small benchmark with the trained policy (a few minutes)
python mtds_gnn_rl_final.py --profile paper --no-train --load checkpoints/seed0.pt \
    --families er,ba,grid --sizes 200,1000 --seeds 1 --no-ablation --outdir out_quick
```

Every run writes `results_raw.csv` (one row per instance and method, including the selected vertex IDs), `results.csv`, `tables.tex`, `run.log` and `run_meta.json` to `--outdir`. Every reported solution is checked to be a valid total dominating set.

### Important command-line options

| Option | Meaning |
|---|---|
| `--profile paper` | settings used in the paper (150 min training, 3 seeds per family/size, …) |
| `--train-minutes`, `--seed`, `--shaping` | training budget, random seed, reward-shaping weight λ (0 disables shaping) |
| `--no-train --load FILE` | evaluate a saved checkpoint without training |
| `--families`, `--sizes`, `--seeds` | benchmark families (`er,ba,ws,rgg,plc,grid,tri,hex`), sizes and instances per (family, size) |
| `--ls-seconds`, `--rollouts` | ILS time budget per run, number of sampled rollouts |
| `--no-exact`, `--no-lp`, `--no-ls`, `--no-ablation`, `--no-bench` | skip parts of the pipeline |
| `--multi-gpu actor_learner` | actor on one GPU, learner on the other (used for training) |

Run `python mtds_gnn_rl_final.py --help` for all options.

## Reproducing the paper

### 1. Experiments

[`scripts/reproduce_experiments.sh`](scripts/reproduce_experiments.sh) lists the exact command of every run. The table below shows how they map to `results/`.

| Run | Output folder in `results/` | Wall-clock time (2 × T4) |
|---|---|---|
| Train seed 0 / 42 / 123 / λ = 0 | `training/<name>/` (log; checkpoint in `checkpoints/`) | 150 min each |
| Main benchmark, seed 0 (n = 200–5000, exact + LP, ILS 5 s) | `main_seed0/` | 36 min |
| Main benchmark, equal time (ILS 15 s) | `main_seed0_equaltime_ils15/` (log only) | ~1 h |
| Main benchmark, seeds 42, 123, λ = 0 | `main_seed42/`, `main_seed123/`, `main_seed0_no_shaping/` | 24 min each |
| Same-seed retraining check (seed 42, 2nd run) | `main_seed42_retrain/`, `training/seed42_retrain/` | — |
| Large benchmark (n = 10k–50k, LP, ILS 5 s, decoding ablation) | `large_seed0/` | 3.0 h |
| Large benchmark, equal time (ILS 35 / 75 / 120 s) | `large_equaltime_10k/`, `_20k/`, `_50k/` | 29 / 62 / 102 min |

Instances are generated deterministically from the instance seed (`1000·s + n`), so every run uses exactly the same graphs. GPU computation is not bit-reproducible, and ILS is time-bounded. Re-running therefore gives statistically equivalent, but not always identical, numbers.

### 2. Analysis (tables and figures)

The analysis scripts use only the Python standard library (no NumPy or pandas). They read `results/` and print every number used in the paper:

```bash
bash analysis/run_all.sh          # writes analysis/output/*.txt and analysis/figdata/*.tex
```

| Script | Paper content |
|---|---|
| `multiseed.py`, `multiseed_tables.py` | three-seed comparisons, equal-time test, optimal-solution table, per-family table, shaping ablation, same-seed check |
| `paper_tables.py` | seed-0 tables per family and size, LP gaps, run times |
| `large.py`, `large_equaltime.py` | large-graph benchmark and equal-time comparison |
| `ablation_decoding.py` | decoding ablation |
| `paper_figures.py` | data for the training-curve and grid-solution figures |
| `analyse.py`, `equaltime.py` | general tools for one `results_raw.csv` or for two run logs |

Statistics are computed over **distinct graphs**: lattices do not depend on the instance seed, so their three runs are averaged. This gives 90 main and 54 large graphs. Tests are two-sided Wilcoxon signed-rank tests with Holm correction, plus 95% bootstrap confidence intervals (10,000 resamples).

## Output format (`results_raw.csv`)

| Column | Meaning |
|---|---|
| `instance`, `family`, `n`, `n_target`, `m`, `avg_deg` | graph identity and size |
| `method` | `Greedy`, `Greedy+ILS`, `GNN-RL`, `GNN-RL (sampled)`, `GNN-RL+ILS`, `Exact-ILP`, `LP-LB` |
| `size`, `seconds` | solution size \|D\| and wall-clock time |
| `feasible`, `status` | verified TDS; `OPTIMAL` / `FEASIBLE` / `OK` / time-out status |
| `selected_vertices` | the vertex IDs of the solution |
| `forward_passes`, `rollouts`, `lp_value` | decoding statistics and LP value |

## Notes

- `results/training/seed0/run.log` is the original seed-0 training run, made with an earlier revision of the same script. That revision differs only in evaluation code (GNN-RL+ILS timing now includes the whole pipeline, and selected vertex IDs are saved); the training and model code are identical, and the checkpoint is `checkpoints/seed0.pt`. The benchmark at the end of that log comes from the older evaluation code and is **not** used in the paper.
- Kaggle usernames in dataset paths inside the logs have been replaced by `<kaggle-user>`.

## Citation

If you use this code, please cite the research paper:

@inproceedings{vaishnavi_mtds_gnn_rl,
  title  = {Learning to solve the minimum total dominating set problem with {GNN} and reinforcement learning: a comparison with exact and greedy methods},
  author = {Vaishnavi and Tripathi, Vikash and Galib, Mirza}
}
```bibtex

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).
