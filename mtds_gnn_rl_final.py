#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
===============================================================================
 MTDS-Solve : Minimum Total Dominating Set on General Graphs
              Exact (ILP+kernelization)  vs.  Greedy(+ILS)  vs.  GNN + Deep RL
===============================================================================

PROBLEM
-------
Given an undirected simple graph G = (V, E) with no isolated vertices, a set
D subset of V is a TOTAL dominating set (TDS) iff

        for all v in V :  N(v) cap D  !=  empty set                        (TD)

i.e. *every* vertex - including the vertices of D themselves - must have a
neighbour inside D.  (Contrast with ordinary domination, where v in D dominates
itself.)  The Minimum Total Dominating Set problem (MTDS) asks for a TDS of
minimum cardinality gamma_t(G).  MTDS is NP-hard and is not approximable below
(1 - eps) ln n unless P = NP; it is strictly harder than domination in the sense
that gamma(G) <= gamma_t(G) <= 2 gamma(G), and a graph with an isolated vertex
admits no TDS at all.

This file implements and compares three solvers, end to end, with a publishable
experimental protocol:

  (A) EXACT      Kernelization (pendant forcing + neighbourhood column/row
                 domination) + connected-component decomposition + branch-and-cut
                 ILP (OR-Tools CP-SAT -> HiGHS -> CBC, first one available),
                 optionally warm-started with the learned heuristic's incumbent.
                 Also produces a *certified LP lower bound* (HiGHS) that remains
                 computable far beyond the reach of the exact solver, so that
                 large-instance quality can still be bounded rigorously.

  (B) GREEDY     Scale-free O(m + n log n)-style vectorised greedy (maximum
                 newly-totally-dominated gain), followed by an exact redundancy
                 elimination pass, optionally followed by a time-budgeted
                 iterated local search (ruin-and-recreate).  This is the
                 classical ln(Delta)+1 approximation and the strongest
                 non-learned baseline used in the domination literature.

  (C) GNN + RL   A message-passing graph neural network trained *from scratch*,
                 with no labelled data, by Double Dueling DQN with prioritised
                 n-step replay, to construct a TDS one vertex at a time.
                 Trained only on graphs with <= a few hundred vertices and
                 evaluated zero-shot on graphs with 5,000 - 50,000+ vertices.

-------------------------------------------------------------------------------
METHODOLOGICAL CONTRIBUTIONS (what makes this more than a re-implementation of
Chen, Liu & He, Appl. Math. Comput. 474 (2024) 128717)
-------------------------------------------------------------------------------
1. TOTAL domination (harder variant, different feasibility structure: masking a
   vertex's *closed* neighbourhood is unsound here - only the open
   neighbourhood becomes dominated, and a selected vertex still needs a
   neighbour in D).

2. Proposition 1 (safe action masking).  At any partial state with set D, it is
   sufficient to restrict the action space to
          A(D) = { v : |N(v) \ Dom(D)| >= 1 },  Dom(D) = { w : N(w) cap D != {} }.
   Proof sketch: let D* be any *minimal* TDS.  Minimality implies every
   v in D* owns a private vertex p(v) in N(v) totally dominated only by v.
   Order D* arbitrarily; at each prefix, the next vertex v still has p(v)
   undominated, hence positive gain.  Therefore every minimal - in particular
   every minimum - TDS is reachable under A(D).  The mask is thus
   optimality-preserving while shrinking the branching factor by orders of
   magnitude on large sparse graphs.

3. SCALE-INVARIANT, OBJECTIVE-ALIGNED, DENSELY-SHAPED RETURN.
   (a) Alignment.  The base reward is r_t = -1/n, so the undiscounted return of
       an episode is exactly -|D|/n: maximising return *is* minimising
       cardinality.  This matters - the coverage-change reward used by Chen et
       al. (2024) is not an affine function of |D|, so its optimal policy is in
       general not a minimum dominating set.
   (b) Density.  A pure -1/n signal makes every action look identical at the
       moment it is taken, and the whole action gap (~1/n) is swamped by TD
       noise.  We therefore add potential-based shaping (Ng, Harada & Russell,
       1999) with potential  Phi(s) = -lambda * |undominated(s)| / n :
           r'_t = -1/n + lambda * (newly totally dominated at t) / n.
       Because Phi is a state potential and gamma = 1, the shaped return equals
       the true return plus the constant lambda for *every* trajectory, so the
       optimal policy is provably unchanged - we get a dense, greedy-like
       learning signal for free without biasing the objective.  With lambda = 1
       a myopic agent reduces exactly to the classical greedy heuristic, so the
       policy starts from a strong prior and learns the long-horizon correction.
   (c) Scale invariance.  Returns stay in a fixed range for every graph size, so
       a network trained on n ~ 100 transfers to n = 50,000 without value-range
       extrapolation - the single biggest obstacle to size generalisation in
       S2V-DQN-style constructive RL.

4. SPMM-BASED MESSAGE PASSING.  Aggregation is done with sparse-dense matrix
   products (O(|E| + n h) memory) instead of the usual gather/scatter over
   edges (O(|E| h) memory), which is what actually allows a *single* forward
   pass on a 50k-vertex, multi-million-edge graph on one 16 GB T4.

5. CONFLICT-FREE PARALLEL DECODING.  A constructive policy needs |D| forward
   passes.  We prove that if two candidate vertices have disjoint undominated
   neighbourhoods, committing both in the same round leaves each other's gain
   (and hence each other's local evidence) untouched.  We therefore commit a
   maximal conflict-free prefix of the Q-ordering per round, cutting the number
   of network evaluations by 1-2 orders of magnitude with negligible quality
   loss (the k=1 setting recovers exact sequential decoding, and we ablate it).

6. HYBRID DUAL-GPU ACTOR/LEARNER.  Kaggle's 2x T4 is used as a miniature Ape-X:
   environment rollouts + periodic validation run on GPU1 under no_grad while
   the DDQN learner owns GPU0.  A manual data-parallel learner is also provided.

7. RIGOROUS EVALUATION.  Certified LP lower bounds, exact optima where
   reachable, paired Wilcoxon signed-rank tests, equal-time local-search
   comparisons, ablations, LaTeX/CSV export, and publication-grade figures.

-------------------------------------------------------------------------------
HOW TO RUN (Kaggle, 2 x T4)
-------------------------------------------------------------------------------
  # notebook cell
  !python mtds_gnn_rl.py --profile standard --outdir /kaggle/working/mtds_out

  # or inside a notebook without a shell
  import mtds_gnn_rl as M
  M.main(["--profile", "standard", "--outdir", "/kaggle/working/mtds_out"])

Profiles                      train      benchmark
  --profile quick             3 min      n <= 1,000                 (~10 min total)
  --profile standard         30 min      n <= 10,000                (~1.5 h total)
  --profile full            180 min      n <= 50,000 + ablations    (~6 h total)

Solution quality of the learned policy is a direct function of the number of
gradient steps, so on a long Kaggle session prefer a bigger budget explicitly:
  !python mtds_gnn_rl.py --profile full --train-minutes 240

Other useful flags
  --selftest                 run the correctness test-suite and exit
  --no-train --load CKPT     benchmark a previously trained checkpoint
  --max-n 50000              largest benchmark instance
  --families er,ba,ws,rgg,plc,grid,tri,hex
  --graph-file path.edgelist solve one user-supplied graph with all methods

Dependencies: numpy, scipy, torch (CUDA optional), pandas, matplotlib,
networkx (optional), ortools (optional - auto-detected).
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph as _csgraph

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# Optional dependencies - every one of them is degraded gracefully.
# --------------------------------------------------------------------------- #
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _HAS_TORCH = False

try:
    import networkx as nx

    _HAS_NX = True
except Exception:  # pragma: no cover
    nx = None
    _HAS_NX = False

try:
    from ortools.sat.python import cp_model as _cp_model

    _HAS_ORTOOLS = True
except Exception:  # pragma: no cover
    _cp_model = None
    _HAS_ORTOOLS = False

try:
    from scipy.optimize import linprog as _linprog
    from scipy.optimize import milp as _milp
    from scipy.optimize import LinearConstraint as _LinearConstraint
    from scipy.optimize import Bounds as _Bounds

    _HAS_HIGHS_MILP = True
except Exception:  # pragma: no cover
    _milp = None
    _LinearConstraint = None
    _Bounds = None
    _HAS_HIGHS_MILP = False
    try:
        from scipy.optimize import linprog as _linprog
    except Exception:
        _linprog = None

try:
    import pulp as _pulp

    _HAS_PULP = True
except Exception:  # pragma: no cover
    _pulp = None
    _HAS_PULP = False

try:
    import pandas as pd

    _HAS_PANDAS = True
except Exception:  # pragma: no cover
    pd = None
    _HAS_PANDAS = False

try:
    from scipy.stats import wilcoxon as _wilcoxon

    _HAS_WILCOXON = True
except Exception:  # pragma: no cover
    _wilcoxon = None
    _HAS_WILCOXON = False


# =========================================================================== #
# 0.  Infrastructure: logging, seeding, devices
# =========================================================================== #

_T0 = time.time()
_LOG_FILE: Optional[Any] = None


def log(msg: str = "", level: str = "INFO") -> None:
    """Timestamped logger that mirrors to a file when one is open."""
    line = f"[{time.time() - _T0:8.1f}s][{level:<5}] {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        _LOG_FILE.write(line + "\n")
        _LOG_FILE.flush()


def banner(title: str) -> None:
    log("")
    log("=" * 78)
    log(f"  {title}")
    log("=" * 78)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


class DeviceManager:
    """
    Resolves the learner / actor device split.

    On Kaggle's 2 x T4 the default ``actor_learner`` mode puts the DDQN learner
    on cuda:0 and every no_grad workload (environment rollouts, validation,
    large-graph inference) on cuda:1, so both accelerators are busy without the
    synchronisation cost of gradient all-reduce.
    """

    def __init__(self, mode: str = "auto"):
        self.cuda = bool(_HAS_TORCH and torch.cuda.is_available())
        self.n_gpu = torch.cuda.device_count() if self.cuda else 0
        if not self.cuda:
            self.mode = "off"
            self.learner = torch.device("cpu") if _HAS_TORCH else "cpu"
            self.actor = self.learner
            self.replicas = [self.learner]
        else:
            if mode in ("auto", "actor_learner"):
                self.mode = "actor_learner" if self.n_gpu >= 2 else "single"
            elif mode == "data_parallel":
                self.mode = "data_parallel" if self.n_gpu >= 2 else "single"
            else:
                self.mode = "single"
            self.learner = torch.device("cuda:0")
            self.actor = torch.device("cuda:1" if self.n_gpu >= 2 else "cuda:0")
            self.replicas = (
                [torch.device(f"cuda:{i}") for i in range(min(2, self.n_gpu))]
                if self.mode == "data_parallel"
                else [self.learner]
            )

    def describe(self) -> str:
        if not self.cuda:
            return "CPU only (no CUDA device visible)"
        names = [torch.cuda.get_device_name(i) for i in range(self.n_gpu)]
        return (
            f"{self.n_gpu} GPU(s): {', '.join(names)} | mode={self.mode} "
            f"| learner={self.learner} actor={self.actor}"
        )


# =========================================================================== #
# 1.  Graph container, generators, I/O
# =========================================================================== #


def _index_dtype(n: int, nnz: int):
    """int32 CSR indices whenever they fit - halves memory and speeds up SpMV."""
    return np.int32 if max(n, nnz) < 2**31 - 2 else np.int64


class Graph:
    """
    Immutable CSR graph.  Undirected, simple (no self-loops, no multi-edges).

    Attributes
    ----------
    n        : number of vertices
    indptr   : int64[n+1]   CSR row pointers
    indices  : int32[2m]    CSR column indices (each edge stored twice)
    deg      : int32[n]
    """

    __slots__ = ("n", "indptr", "indices", "deg", "m", "name", "meta", "_csr", "_cache")

    def __init__(
        self,
        n: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        name: str = "graph",
        meta: Optional[dict] = None,
    ):
        self.n = int(n)
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.deg = (self.indptr[1:] - self.indptr[:-1]).astype(np.int32)
        self.m = int(self.indices.size // 2)
        self.name = name
        self.meta = dict(meta or {})
        self._csr: Optional[sp.csr_matrix] = None
        self._cache: Dict[str, Any] = {}

    # ---------------------------------------------------------------- build --
    @staticmethod
    def from_edges(
        n: int, edges: Iterable, name: str = "graph", meta: Optional[dict] = None
    ) -> "Graph":
        e = np.asarray(list(edges) if not isinstance(edges, np.ndarray) else edges,
                       dtype=np.int64).reshape(-1, 2)
        if e.size:
            e = e[e[:, 0] != e[:, 1]]
        if e.size:
            a = np.minimum(e[:, 0], e[:, 1])
            b = np.maximum(e[:, 0], e[:, 1])
            key = np.unique(a * np.int64(n) + b)
            a = (key // n).astype(np.int64)
            b = (key % n).astype(np.int64)
            src = np.concatenate([a, b])
            dst = np.concatenate([b, a])
            order = np.argsort(src, kind="stable")
            src = src[order]
            dst = dst[order]
        else:
            src = np.empty(0, dtype=np.int64)
            dst = np.empty(0, dtype=np.int64)
        deg = np.bincount(src, minlength=n).astype(np.int64)
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(deg, out=indptr[1:])
        return Graph(n, indptr, dst.astype(np.int32), name=name, meta=meta)

    @staticmethod
    def from_scipy(A: sp.spmatrix, name: str = "graph", meta: Optional[dict] = None) -> "Graph":
        A = sp.csr_matrix(A)
        A.setdiag(0)
        A.eliminate_zeros()
        A = ((A + A.T) > 0).astype(np.int8)
        A = sp.csr_matrix(A)
        A.sort_indices()
        return Graph(A.shape[0], A.indptr, A.indices, name=name, meta=meta)

    @staticmethod
    def from_networkx(G, name: str = "graph", meta: Optional[dict] = None) -> "Graph":
        G = nx.convert_node_labels_to_integers(G, ordering="sorted")
        A = nx.to_scipy_sparse_array(G, format="csr", dtype=np.int8)
        return Graph.from_scipy(A, name=name, meta=meta)

    # ----------------------------------------------------------------- views --
    @property
    def csr(self) -> sp.csr_matrix:
        if self._csr is None:
            data = np.ones(self.indices.size, dtype=np.float32)
            dt = _index_dtype(self.n, self.indices.size)
            self._csr = sp.csr_matrix(
                (data, self.indices.astype(dt, copy=False), self.indptr.astype(dt, copy=False)),
                shape=(self.n, self.n),
            )
        return self._csr

    def neighbors(self, v: int) -> np.ndarray:
        return self.indices[self.indptr[v] : self.indptr[v + 1]]

    def isolated(self) -> np.ndarray:
        return np.nonzero(self.deg == 0)[0]

    @property
    def density(self) -> float:
        return 2.0 * self.m / max(1, self.n * (self.n - 1))

    def __repr__(self) -> str:
        return f"<Graph {self.name} n={self.n} m={self.m} avg_deg={2*self.m/max(1,self.n):.2f}>"


def csr_rows_concat(indptr: np.ndarray, indices: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Concatenate the CSR adjacency lists of ``rows`` without a Python loop."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return np.empty(0, dtype=indices.dtype)
    starts = indptr[rows]
    lens = indptr[rows + 1] - starts
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, dtype=indices.dtype)
    cum = np.cumsum(lens)
    off = np.repeat(cum - lens, lens)
    idx = np.repeat(starts, lens) + (np.arange(total, dtype=np.int64) - off)
    return indices[idx]


# ------------------------------------------------------------------ makers --
def ensure_no_isolated(g: Graph, rng: np.random.Generator, policy: str = "connect") -> Graph:
    """
    A graph with an isolated vertex has *no* total dominating set.  Benchmarks
    therefore repair such vertices.  ``connect`` attaches each isolated vertex
    to a uniformly random non-isolated vertex (keeps n exactly as requested);
    ``drop`` removes them.
    """
    iso = g.isolated()
    if iso.size == 0:
        return g
    if policy == "drop":
        keep = np.nonzero(g.deg > 0)[0]
        A = g.csr[keep][:, keep]
        out = Graph.from_scipy(A, name=g.name, meta={**g.meta, "dropped_isolated": int(iso.size)})
        return out
    good = np.nonzero(g.deg > 0)[0]
    if good.size == 0:  # degenerate: pair everything up
        partners = (np.arange(g.n) + 1) % g.n
        extra = np.stack([np.arange(g.n), partners], axis=1)
    else:
        partners = good[rng.integers(0, good.size, size=iso.size)]
        extra = np.stack([iso, partners], axis=1)
    src = np.repeat(np.arange(g.n, dtype=np.int64), g.deg)
    base = np.stack([src, g.indices.astype(np.int64)], axis=1)
    out = Graph.from_edges(
        g.n, np.concatenate([base, extra], axis=0), name=g.name,
        meta={**g.meta, "repaired_isolated": int(iso.size)},
    )
    return out


def gen_erdos_renyi(n: int, p: float, rng: np.random.Generator) -> Graph:
    """G(n, p).  Sparse regime uses binomial edge-count sampling; dense regime
    streams the upper triangle in row blocks so memory stays bounded."""
    max_e = n * (n - 1) // 2
    if p <= 0.02:
        m = int(rng.binomial(max_e, p))
        if m == 0:
            return Graph.from_edges(n, np.empty((0, 2), np.int64), name=f"ER_{n}")
        draw = int(m * 1.25) + 32
        u = rng.integers(0, n, size=draw, dtype=np.int64)
        v = rng.integers(0, n, size=draw, dtype=np.int64)
        keep = u != v
        u, v = u[keep], v[keep]
        a, b = np.minimum(u, v), np.maximum(u, v)
        key = np.unique(a * np.int64(n) + b)
        if key.size > m:
            key = rng.permutation(key)[:m]
        edges = np.stack([key // n, key % n], axis=1)
    else:
        block = max(1, int(2_000_000 // max(1, n)))
        chunks = []
        for lo in range(0, n - 1, block):
            hi = min(n - 1, lo + block)
            r = rng.random((hi - lo, n))
            rows = np.arange(lo, hi)[:, None]
            cols = np.arange(n)[None, :]
            mask = (r < p) & (cols > rows)
            ii, jj = np.nonzero(mask)
            if ii.size:
                chunks.append(np.stack([ii + lo, jj], axis=1).astype(np.int64))
        edges = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 2), np.int64)
    return Graph.from_edges(n, edges, name=f"ER_{n}", meta={"family": "er", "p": p})


def gen_barabasi_albert(n: int, m: int, rng: np.random.Generator) -> Graph:
    """
    Preferential attachment (Barabasi-Albert).  The "repeated nodes" urn is a
    pre-allocated int64 buffer with a write pointer, so the whole generator is
    O(nm) - the naive ``np.asarray(list)`` per step is O(n^2 m) and stalls well
    before n = 20,000.
    """
    m = max(1, min(m, n - 1))
    n_edges = m * max(0, n - m)
    edges = np.empty((n_edges, 2), dtype=np.int64)
    urn = np.empty(2 * n_edges + 2 * m, dtype=np.int64)
    ptr = 0
    ep = 0
    targets = np.arange(m, dtype=np.int64)
    for src in range(m, n):
        edges[ep : ep + m, 0] = src
        edges[ep : ep + m, 1] = targets
        ep += m
        urn[ptr : ptr + m] = targets
        ptr += m
        urn[ptr : ptr + m] = src
        ptr += m
        picks: set = set()
        guard = 0
        while len(picks) < m and guard < 200 * m:
            guard += 1
            cand = int(urn[rng.integers(0, ptr)])
            if cand != src:
                picks.add(cand)
        while len(picks) < m:  # degenerate fallback
            picks.add(int(rng.integers(0, src)))
        targets = np.fromiter(picks, dtype=np.int64, count=m)
    return Graph.from_edges(n, edges[:ep], name=f"BA_{n}", meta={"family": "ba", "m": m})


def gen_watts_strogatz(n: int, k: int, beta: float, rng: np.random.Generator) -> Graph:
    k = max(2, (k // 2) * 2)
    base = []
    for i in range(n):
        for j in range(1, k // 2 + 1):
            base.append((i, (i + j) % n))
    edges = np.asarray(base, dtype=np.int64)
    rew = rng.random(edges.shape[0]) < beta
    if rew.any():
        edges[rew, 1] = rng.integers(0, n, size=int(rew.sum()))
    return Graph.from_edges(n, edges, name=f"WS_{n}", meta={"family": "ws", "k": k, "beta": beta})


def gen_random_geometric(n: int, avg_deg: float, rng: np.random.Generator) -> Graph:
    """Unit-square random geometric graph with radius calibrated to avg_deg."""
    pts = rng.random((n, 2))
    radius = math.sqrt(avg_deg / (math.pi * max(1, n - 1)))
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        pairs = tree.query_pairs(radius, output_type="ndarray")
    except Exception:  # pragma: no cover
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        pairs = np.argwhere(np.triu(d < radius, 1))
    return Graph.from_edges(
        n, pairs.astype(np.int64), name=f"RGG_{n}",
        meta={"family": "rgg", "radius": radius},
    )


def gen_powerlaw_cluster(n: int, m: int, p: float, rng: np.random.Generator) -> Graph:
    if _HAS_NX:
        G = nx.powerlaw_cluster_graph(n, max(1, m), p, seed=int(rng.integers(0, 2**31 - 1)))
        return Graph.from_networkx(G, name=f"PLC_{n}", meta={"family": "plc", "m": m, "p": p})
    return gen_barabasi_albert(n, m, rng)


def _lattice(kind: str, n_target: int) -> Graph:
    """Grid / triangular / hexagonal lattices with ~n_target vertices."""
    if not _HAS_NX:
        side = int(round(math.sqrt(n_target)))
        edges = []
        for i in range(side):
            for j in range(side):
                v = i * side + j
                if i + 1 < side:
                    edges.append((v, v + side))
                if j + 1 < side:
                    edges.append((v, v + 1))
        return Graph.from_edges(side * side, np.asarray(edges, np.int64),
                                name=f"GRID_{side*side}", meta={"family": "grid"})
    if kind == "grid":
        a = int(round(math.sqrt(n_target)))
        b = max(2, int(round(n_target / max(1, a))))
        G = nx.grid_2d_graph(a, b)
        nm = f"GRID_{a}x{b}"
    elif kind == "tri":
        a = max(2, int(round(math.sqrt(n_target / 2.0))))
        b = max(2, int(round(n_target / max(1, (a + 1)))) - 1)
        G = nx.triangular_lattice_graph(a, b)
        nm = f"TRI_{G.number_of_nodes()}"
    else:
        a = max(2, int(round(math.sqrt(n_target / 4.0))))
        b = max(2, int(round(n_target / max(1, (2 * a + 2)))))
        G = nx.hexagonal_lattice_graph(a, b)
        nm = f"HEX_{G.number_of_nodes()}"
    return Graph.from_networkx(G, name=nm, meta={"family": kind})


FAMILY_MAKERS: Dict[str, Callable[[int, np.random.Generator], Graph]] = {
    # Sparse ER at a constant expected degree of 8, so that difficulty is a
    # function of n alone rather than of n and density jointly.
    "er": lambda n, rng: gen_erdos_renyi(n, min(0.5, 8.0 / max(2, n - 1)), rng),
    "er_dense": lambda n, rng: gen_erdos_renyi(n, min(0.4, max(0.05, 40.0 / max(2, n - 1))), rng),
    "ba": lambda n, rng: gen_barabasi_albert(n, 4, rng),
    "ws": lambda n, rng: gen_watts_strogatz(n, 6, 0.1, rng),
    "rgg": lambda n, rng: gen_random_geometric(n, 8.0, rng),
    "plc": lambda n, rng: gen_powerlaw_cluster(n, 3, 0.3, rng),
    "grid": lambda n, rng: _lattice("grid", n),
    "tri": lambda n, rng: _lattice("tri", n),
    "hex": lambda n, rng: _lattice("hex", n),
}

FAMILY_LABEL = {
    "er": "Erdos-Renyi",
    "er_dense": "Erdos-Renyi (dense)",
    "ba": "Barabasi-Albert",
    "ws": "Watts-Strogatz",
    "rgg": "Random geometric",
    "plc": "Powerlaw-cluster",
    "grid": "Square grid",
    "tri": "Triangular lattice",
    "hex": "Hexagonal lattice",
}


def make_graph(family: str, n: int, seed: int, repair: str = "connect") -> Graph:
    rng = np.random.default_rng(seed)
    g = FAMILY_MAKERS[family](n, rng)
    g = ensure_no_isolated(g, rng, repair)
    g.name = f"{family}_n{g.n}_s{seed}"
    g.meta.setdefault("family", family)
    g.meta["seed"] = seed
    return g


def load_graph_file(path: str) -> Graph:
    """Reads an edge list (``u v`` per line, ``#``/``%`` comments) or a DIMACS
    ``.col``/``.clq`` file; vertex ids are re-indexed to 0..n-1."""
    edges: List[Tuple[int, int]] = []
    nodes: Dict[int, int] = {}

    def idx(x: int) -> int:
        if x not in nodes:
            nodes[x] = len(nodes)
        return nodes[x]

    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.split()
            if parts[0] in ("c", "p"):
                continue
            if parts[0] == "e":
                parts = parts[1:]
            if len(parts) < 2:
                continue
            try:
                u, v = int(float(parts[0])), int(float(parts[1]))
            except ValueError:
                continue
            edges.append((idx(u), idx(v)))
    g = Graph.from_edges(len(nodes), np.asarray(edges, np.int64).reshape(-1, 2),
                         name=os.path.basename(path), meta={"family": "file"})
    return g


# =========================================================================== #
# 2.  Feasibility oracle
# =========================================================================== #


def coverage(g: Graph, S: Sequence[int]) -> np.ndarray:
    """coverage[v] = |N(v) cap S| (number of *neighbours* of v inside S)."""
    x = np.zeros(g.n, dtype=np.float32)
    if len(S):
        x[np.asarray(S, dtype=np.int64)] = 1.0
    return g.csr.dot(x)


def is_total_dominating(g: Graph, S: Sequence[int]) -> bool:
    if g.n == 0:
        return True
    if len(S) == 0:
        return False
    return bool(np.all(coverage(g, S) >= 1.0))


def verify_or_raise(g: Graph, S: Sequence[int], who: str) -> None:
    if not is_total_dominating(g, S):
        bad = int(np.sum(coverage(g, S) < 1.0))
        raise AssertionError(f"{who}: returned an INFEASIBLE set ({bad} vertices uncovered)")


# =========================================================================== #
# 3.  Baseline (B): greedy, redundancy elimination, iterated local search
# =========================================================================== #


def greedy_complete(
    g: Graph,
    selected: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Complete ``selected`` (a boolean mask, possibly all-False) into a total
    dominating set by repeatedly adding the vertex that newly totally dominates
    the largest number of vertices.

    ``alpha < 1`` turns this into a GRASP-style randomised greedy: the next
    vertex is drawn uniformly from the restricted candidate list
    ``{v : gain(v) >= alpha * gain_max}``.

    Complexity: O(m) total gain maintenance (each vertex is newly dominated at
    most once) plus O(n) per selection for the arg-max, i.e. O(m + n|D|).
    All inner work is vectorised over numpy, so it scales to millions of edges.
    """
    n, indptr, indices = g.n, g.indptr, g.indices
    sel = np.zeros(n, dtype=bool) if selected is None else selected.copy()
    A = g.csr

    cover = A.dot(sel.astype(np.float32))
    dominated = cover > 0
    gain = A.dot((~dominated).astype(np.float32)).astype(np.int64)
    n_undom = int((~dominated).sum())
    added: List[int] = []

    # Feasibility guard: without a neighbour, a vertex can never be dominated.
    if np.any(g.deg == 0):
        raise ValueError("graph has isolated vertices: no total dominating set exists")

    work = gain.copy()
    work[sel] = -1
    while n_undom > 0:
        if alpha >= 1.0 or rng is None:
            v = int(np.argmax(work))
        else:
            gmax = int(work.max())
            thr = max(1, int(math.ceil(alpha * gmax)))
            cand = np.nonzero(work >= thr)[0]
            v = int(cand[rng.integers(0, cand.size)])
        if work[v] <= 0:  # unreachable under Proposition 1, kept as a guard
            break
        sel[v] = True
        added.append(v)
        nb = indices[indptr[v] : indptr[v + 1]].astype(np.int64)
        newly = nb[~dominated[nb]]
        if newly.size:
            dominated[newly] = True
            n_undom -= int(newly.size)
            touched = csr_rows_concat(indptr, indices, newly).astype(np.int64)
            dec = np.bincount(touched, minlength=n)
            work -= dec
        work[v] = -1
    if selected is None:
        return np.asarray(sorted(added), dtype=np.int64)
    return np.asarray(sorted(np.nonzero(sel)[0]), dtype=np.int64)


def prune_redundant(g: Graph, S: Sequence[int], orders: Sequence[str] = ("reverse", "degree", "random"),
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Exact redundancy elimination: remove v from D whenever every w in N(v) keeps
    at least one other neighbour in D.  Several removal orders are tried and the
    smallest result is kept (removal order matters; the union of orders is a
    cheap and strictly-improving post-process).
    """
    S = np.asarray(sorted(set(int(x) for x in S)), dtype=np.int64)
    if S.size == 0:
        return S
    rng = rng or np.random.default_rng(0)
    best = S
    base_cover = coverage(g, S)
    for mode in orders:
        if mode == "reverse":
            order = S[::-1].copy()
        elif mode == "degree":
            order = S[np.argsort(g.deg[S], kind="stable")]
        else:
            order = rng.permutation(S)
        cover = base_cover.copy()
        keep = np.ones(g.n, dtype=bool)
        removed = 0
        for v in order:
            nb = g.neighbors(int(v))
            if nb.size == 0:
                continue
            if float(cover[nb].min()) >= 2.0:
                cover[nb] -= 1.0
                keep[v] = False
                removed += 1
        if removed:
            cand = S[keep[S]]
            if cand.size < best.size:
                best = cand
    return best


def greedy_mtds(g: Graph, rng: Optional[np.random.Generator] = None, prune: bool = True) -> np.ndarray:
    D = greedy_complete(g, None, None, 1.0)
    if prune:
        D = prune_redundant(g, D, rng=rng)
    return D


def multistart_greedy(g: Graph, restarts: int, seconds: float, rng: np.random.Generator,
                      alpha: float = 0.85) -> np.ndarray:
    best = greedy_mtds(g, rng=rng, prune=True)
    t_end = time.time() + seconds
    for _ in range(max(0, restarts - 1)):
        if time.time() > t_end:
            break
        D = greedy_complete(g, None, rng, alpha)
        D = prune_redundant(g, D, rng=rng)
        if D.size < best.size:
            best = D
    return best


def iterated_local_search(g: Graph, S: np.ndarray, seconds: float,
                          rng: np.random.Generator, destroy_frac: float = 0.18) -> np.ndarray:
    """
    Ruin-and-recreate ILS.  Each iteration removes a random slice of the
    incumbent, repairs greedily (randomised), prunes, and accepts on <=.  This
    is the strongest classical baseline we compare against, and the *same*
    routine is applied to the GNN output so that the learned component is
    evaluated under an equal-time protocol.
    """
    if seconds <= 0 or S.size == 0:
        return S
    best = S.copy()
    cur = S.copy()
    t_end = time.time() + seconds
    it = 0
    while time.time() < t_end:
        it += 1
        k = max(1, int(round(destroy_frac * cur.size * (0.5 + rng.random()))))
        k = min(k, max(1, cur.size - 1))
        drop = rng.choice(cur.size, size=k, replace=False)
        keep_mask = np.ones(cur.size, dtype=bool)
        keep_mask[drop] = False
        sel = np.zeros(g.n, dtype=bool)
        sel[cur[keep_mask]] = True
        cand = greedy_complete(g, sel, rng, alpha=0.9 if rng.random() < 0.5 else 1.0)
        cand = prune_redundant(g, cand, orders=("reverse", "random"), rng=rng)
        if cand.size <= cur.size:
            cur = cand
        if cand.size < best.size:
            best = cand.copy()
        elif it % 40 == 0:
            cur = best.copy()
    return best


# =========================================================================== #
# 4.  Method (A): kernelization + exact ILP + certified LP lower bound
# =========================================================================== #


@dataclass
class ExactResult:
    size: Optional[int]
    solution: Optional[np.ndarray]
    status: str
    lower_bound: float
    seconds: float
    solver: str
    n_vars: int
    n_cons: int
    reductions: Dict[str, int] = field(default_factory=dict)

    @property
    def proven_optimal(self) -> bool:
        return self.status == "OPTIMAL"


def _neighborhood_subset_pairs(g: Graph, budget: int = 40_000_000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detects the neighbourhood-containment relation  N(u) subset-eq N(v),  u != v.

    Returns two boolean arrays:
      col_dom[u] = True  ->  x_u can be fixed to 0        (column domination)
      row_dom[v] = True  ->  constraint of v is implied   (row domination)

    Tie-breaking by key(u) = (deg(u), -u) makes the relation a strict partial
    order, so no cyclic elimination can occur and at least one vertex of every
    twin class always survives (see the proof sketch in the module docstring).

    Candidate generation: any v with N(u) subset-eq N(v) must be adjacent to the
    minimum-degree neighbour w0 of u, so only N(w0) is scanned.
    """
    n = g.n
    col_dom = np.zeros(n, dtype=bool)
    row_dom = np.zeros(n, dtype=bool)
    indptr, indices, deg = g.indptr, g.indices, g.deg
    mark = np.zeros(n, dtype=bool)
    spent = 0
    for u in range(n):
        du = int(deg[u])
        if du == 0:
            continue
        nb_u = indices[indptr[u] : indptr[u + 1]]
        w0 = int(nb_u[np.argmin(deg[nb_u])])
        cands = indices[indptr[w0] : indptr[w0 + 1]]
        est = int(deg[cands].sum()) + du
        if spent + est > budget:
            break
        spent += est
        mark[nb_u] = True
        for v in cands:
            v = int(v)
            if v == u:
                continue
            dv = int(deg[v])
            if dv < du:
                continue
            nb_v = indices[indptr[v] : indptr[v + 1]]
            if int(mark[nb_v].sum()) != du:
                continue
            # N(u) subset-eq N(v)
            if dv > du or v < u:
                col_dom[u] = True          # keep the "larger" vertex v
            if dv > du or u < v:
                row_dom[v] = True          # constraint of v implied by that of u
        mark[nb_u] = False
    return col_dom, row_dom


def lp_lower_bound(g: Graph, time_limit: float = 120.0, max_n: int = 200_000) -> Tuple[float, str, float]:
    """
    Solves  min 1^T x  s.t.  A x >= 1, 0 <= x <= 1  with HiGHS.

    Any feasible TDS is integral-feasible for this relaxation, hence
    ceil(LP) <= gamma_t(G): a *certified* lower bound that remains tractable on
    instances far beyond the exact solver, which is what lets us report rigorous
    quality guarantees at n = 10,000+.

    The covering LP of a near-regular random graph is massively primal
    degenerate, and dual simplex stalls on it (75 s at n = 5,000).  The
    interior-point method solves the identical problem in 3 s, so it is tried
    first and simplex is kept only as a fallback.
    """
    t0 = time.time()
    if _linprog is None or g.n > max_n:
        return float("nan"), "SKIPPED", 0.0
    A = sp.csr_matrix(g.csr, dtype=np.float64)
    c = np.ones(g.n)
    b = -np.ones(g.n)
    last = "LP_UNSOLVED"
    for meth in ("highs-ipm", "highs-ds"):
        remaining = time_limit - (time.time() - t0)
        if remaining <= 1.0:
            break
        try:
            res = _linprog(c=c, A_ub=-A, b_ub=b, bounds=(0.0, 1.0), method=meth,
                           options={"time_limit": remaining, "presolve": True})
            if res.status == 0 and res.fun is not None:
                return float(res.fun), "OPTIMAL", time.time() - t0
            last = f"LP_{res.status}"
        except Exception as exc:  # pragma: no cover
            last = f"LP_ERROR:{type(exc).__name__}"
    return float("nan"), last, time.time() - t0


def _cpsat_bound(solver, fallback: float) -> float:
    """OR-Tools renamed BestObjectiveBound() -> best_objective_bound across 9.x."""
    for attr in ("best_objective_bound", "BestObjectiveBound"):
        if hasattr(solver, attr):
            v = getattr(solver, attr)
            try:
                return float(v() if callable(v) else v)
            except Exception:
                continue
    return fallback


def certified_lb(lp_value: float) -> Optional[int]:
    """
    Round an LP objective up to a *safe* integer lower bound.  The interior-point
    solver returns a point that may exceed the true optimum by O(1e-8); the
    guard below absorbs that so ceil() can never overstate the bound.
    """
    if lp_value != lp_value:  # NaN
        return None
    return int(math.ceil(lp_value * (1.0 - 1e-9) - 1e-6))


def _solve_ilp_cpsat(var_nodes, cons_rows, time_limit, threads, hint_set):
    model = _cp_model.CpModel()
    pos = {int(v): i for i, v in enumerate(var_nodes)}
    x = [model.NewBoolVar(f"x{i}") for i in range(len(var_nodes))]
    for row in cons_rows:
        model.AddAtLeastOne([x[pos[int(u)]] for u in row])
    model.Minimize(sum(x))
    if hint_set:
        try:  # a good incumbent from the learned policy prunes the search tree
            for v, i in pos.items():
                model.AddHint(x[i], 1 if v in hint_set else 0)
        except Exception:
            pass
    solver = _cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = int(max(1, threads))
    solver.parameters.log_search_progress = False
    st = solver.Solve(model)
    if st in (_cp_model.OPTIMAL, _cp_model.FEASIBLE):
        chosen = [int(v) for v, i in pos.items() if solver.Value(x[i]) == 1]
        label = "OPTIMAL" if st == _cp_model.OPTIMAL else "FEASIBLE"
        return chosen, label, _cpsat_bound(solver, float(len(chosen)))
    if st == _cp_model.INFEASIBLE:
        return None, "INFEASIBLE", float("inf")
    return None, "UNKNOWN", 0.0


def _solve_ilp_highs(var_nodes, cons_rows, time_limit, hint_set):
    nv = len(var_nodes)
    pos = {int(v): i for i, v in enumerate(var_nodes)}
    rows, cols = [], []
    for r, row in enumerate(cons_rows):
        for u in row:
            rows.append(r)
            cols.append(pos[int(u)])
    A = sp.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(cons_rows), nv), dtype=np.float64
    )
    cons = _LinearConstraint(A, lb=np.ones(len(cons_rows)), ub=np.full(len(cons_rows), np.inf))
    res = _milp(
        c=np.ones(nv),
        constraints=cons,
        integrality=np.ones(nv),
        bounds=_Bounds(0, 1),
        options={"time_limit": float(time_limit), "presolve": True, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return None, "UNKNOWN", float(getattr(res, "mip_dual_bound", 0.0) or 0.0)
    chosen = [int(var_nodes[i]) for i in np.nonzero(np.asarray(res.x) > 0.5)[0]]
    status = "OPTIMAL" if res.status == 0 else "FEASIBLE"
    lb = float(getattr(res, "mip_dual_bound", len(chosen)) or len(chosen))
    return chosen, status, lb


def _solve_ilp_pulp(var_nodes, cons_rows, time_limit, hint_set):
    prob = _pulp.LpProblem("mtds", _pulp.LpMinimize)
    x = {int(v): _pulp.LpVariable(f"x{v}", cat="Binary") for v in var_nodes}
    prob += _pulp.lpSum(x.values())
    for row in cons_rows:
        prob += _pulp.lpSum(x[int(u)] for u in row) >= 1
    prob.solve(_pulp.PULP_CBC_CMD(msg=0, timeLimit=int(time_limit)))
    st = _pulp.LpStatus[prob.status]
    if st not in ("Optimal",):
        return None, "UNKNOWN", 0.0
    chosen = [v for v in x if x[v].value() is not None and x[v].value() > 0.5]
    return chosen, "OPTIMAL", float(len(chosen))


def exact_mtds(
    g: Graph,
    time_limit: float = 60.0,
    threads: int = 8,
    warm_start: Optional[Sequence[int]] = None,
    use_reductions: bool = True,
    decompose: bool = True,
    verbose: bool = False,
) -> ExactResult:
    """
    Exact MTDS via kernelization + component decomposition + ILP.

    Kernelization
      R0  isolated vertex            -> infeasible (no TDS exists)
      R1  pendant/support forcing    -> deg(w)=1, N(w)={v}  =>  v in D
      R2  column domination          -> N(u) subset-eq N(v) =>  x_u = 0
      R3  row domination             -> N(u) subset-eq N(v) =>  constraint of v
                                        is implied and can be dropped
    Each rule is optimality preserving; the resulting kernel is split into
    connected components of the variable-constraint incidence graph and solved
    independently (the objective is separable), which is what turns instances
    with several hundred vertices from hopeless into routine.
    """
    t0 = time.time()
    red = {"forced": 0, "col_dom": 0, "row_dom": 0, "components": 0}

    if np.any(g.deg == 0):
        return ExactResult(None, None, "INFEASIBLE", float("inf"), time.time() - t0,
                           "none", 0, 0, red)

    forced = np.zeros(g.n, dtype=bool)
    if use_reductions:
        pend = np.nonzero(g.deg == 1)[0]
        if pend.size:
            sup = g.indices[g.indptr[pend]]
            forced[np.unique(sup)] = True
        red["forced"] = int(forced.sum())

    col_dom = np.zeros(g.n, dtype=bool)
    row_dom = np.zeros(g.n, dtype=bool)
    if use_reductions and g.n <= 20000:
        col_dom, row_dom = _neighborhood_subset_pairs(g)
        col_dom &= ~forced
        red["col_dom"] = int(col_dom.sum())
        red["row_dom"] = int(row_dom.sum())

    dominated = coverage(g, np.nonzero(forced)[0]) > 0 if forced.any() else np.zeros(g.n, bool)

    var_mask = ~(forced | col_dom)
    var_nodes = np.nonzero(var_mask)[0]
    need = np.nonzero(~dominated & ~row_dom)[0]

    cons_rows: List[np.ndarray] = []
    for w in need:
        row = g.neighbors(int(w))
        row = row[var_mask[row]]
        if row.size == 0:
            # Should be impossible (proof in docstring); recover by disabling R2.
            if verbose:
                log("kernel produced an empty row - retrying without reductions", "WARN")
            return exact_mtds(g, time_limit, threads, warm_start, False, decompose, verbose)
        cons_rows.append(row.astype(np.int64))

    base = [int(v) for v in np.nonzero(forced)[0]]
    if not cons_rows:
        D = np.asarray(sorted(base), dtype=np.int64)
        return ExactResult(int(D.size), D, "OPTIMAL", float(D.size), time.time() - t0,
                           "kernel", 0, 0, red)

    # -------- component decomposition of the variable/constraint hypergraph ---
    groups: List[Tuple[np.ndarray, List[np.ndarray]]]
    if decompose and len(cons_rows) > 1:
        vidx = {int(v): i for i, v in enumerate(var_nodes)}
        rows, cols = [], []
        for r, row in enumerate(cons_rows):
            for u in row:
                rows.append(r)
                cols.append(vidx[int(u)])
        M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                          shape=(len(cons_rows), var_nodes.size))
        big = sp.bmat([[None, M], [M.T, None]], format="csr")
        ncomp, labels = _csgraph.connected_components(big, directed=False)
        red["components"] = int(ncomp)
        groups = []
        rl = labels[: len(cons_rows)]
        vl = labels[len(cons_rows) :]
        for c in range(ncomp):
            rsel = np.nonzero(rl == c)[0]
            vsel = var_nodes[np.nonzero(vl == c)[0]]
            if rsel.size == 0 or vsel.size == 0:
                continue
            groups.append((vsel, [cons_rows[i] for i in rsel]))
    else:
        red["components"] = 1
        groups = [(var_nodes, cons_rows)]

    # NB: `warm_start or []` is wrong here - warm_start is a numpy array, and
    # truth-testing a multi-element array raises ValueError.  Test for None.
    hint = set() if warm_start is None else {int(v) for v in warm_start}
    chosen_all: List[int] = list(base)
    lb_total = float(len(base))
    status = "OPTIMAL"
    solver_name = "cpsat" if _HAS_ORTOOLS else ("highs" if _HAS_HIGHS_MILP else "cbc")
    n_vars = int(var_nodes.size)
    n_cons = int(len(cons_rows))

    groups.sort(key=lambda gr: gr[0].size)
    remaining = float(time_limit)
    for vsel, rsel in groups:
        if remaining <= 0.1:
            status = "TIMEOUT"
            break
        tl = max(0.5, remaining)
        tg0 = time.time()
        try:
            if _HAS_ORTOOLS:
                sol, st, lb = _solve_ilp_cpsat(vsel, rsel, tl, threads, hint)
            elif _HAS_HIGHS_MILP:
                sol, st, lb = _solve_ilp_highs(vsel, rsel, tl, hint)
            elif _HAS_PULP:
                sol, st, lb = _solve_ilp_pulp(vsel, rsel, tl, hint)
            else:
                return ExactResult(None, None, "NO_SOLVER", float("nan"),
                                   time.time() - t0, "none", n_vars, n_cons, red)
        except Exception as exc:  # pragma: no cover
            log(f"exact solver error: {exc}", "WARN")
            sol, st, lb = None, "ERROR", 0.0
        remaining -= time.time() - tg0
        if sol is None:
            status = "TIMEOUT" if st in ("UNKNOWN", "TIMEOUT") else st
            break
        chosen_all.extend(sol)
        lb_total += lb
        if st != "OPTIMAL":
            status = "FEASIBLE"

    dt = time.time() - t0
    if status in ("TIMEOUT", "ERROR", "INFEASIBLE"):
        return ExactResult(None, None, status, lb_total, dt, solver_name, n_vars, n_cons, red)

    D = np.asarray(sorted(set(chosen_all)), dtype=np.int64)
    if not is_total_dominating(g, D):
        if use_reductions:
            log("kernel verification failed - re-solving without reductions", "WARN")
            return exact_mtds(g, time_limit, threads, warm_start, False, decompose, verbose)
        return ExactResult(None, None, "VERIFY_FAILED", lb_total, dt, solver_name, n_vars, n_cons, red)
    return ExactResult(int(D.size), D, status, lb_total, dt, solver_name, n_vars, n_cons, red)


def brute_force_mtds(g: Graph, max_n: int = 22) -> Optional[np.ndarray]:
    """Reference oracle for the test-suite (bitmask enumeration, tiny graphs)."""
    import itertools

    if g.n > max_n:
        return None
    masks = [0] * g.n
    for v in range(g.n):
        b = 0
        for u in g.neighbors(v):
            b |= 1 << int(u)
        masks[v] = b
    full = (1 << g.n) - 1
    for k in range(1, g.n + 1):
        for comb in itertools.combinations(range(g.n), k):
            acc = 0
            for v in comb:
                acc |= masks[v]
                if acc == full:
                    break
            if acc == full:
                return np.asarray(comb, dtype=np.int64)
    return None


# =========================================================================== #
# 5.  MDP: batched numpy environment (shared by training and inference)
# =========================================================================== #

N_FEATURES = 13
_EPS = 1e-8


class GraphBatch:
    """
    Block-diagonal union of several graphs, held once in scipy-CSR (for O(|E|)
    state updates) and once in torch-sparse (for O(|E| + n h) message passing).
    """

    def __init__(self, graphs: Sequence[Graph], device=None, build_torch: bool = True):
        self.graphs = list(graphs)
        self.B = len(graphs)
        self.sizes = np.asarray([g.n for g in graphs], dtype=np.int64)
        self.starts = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum(self.sizes[:-1])]
        ).astype(np.int64)
        self.N = int(self.sizes.sum())
        self.batch = np.repeat(np.arange(self.B, dtype=np.int64), self.sizes)

        indptr = np.zeros(self.N + 1, dtype=np.int64)
        idx_parts = []
        off_e = 0
        for i, g in enumerate(graphs):
            s = int(self.starts[i])
            indptr[s + 1 : s + g.n + 1] = g.indptr[1:] + off_e
            idx_parts.append(g.indices.astype(np.int64) + s)
            off_e += g.indices.size
        self.indptr = indptr
        self.indices = np.concatenate(idx_parts) if idx_parts else np.empty(0, np.int64)
        self.deg = (self.indptr[1:] - self.indptr[:-1]).astype(np.float32)
        self.inv_deg = 1.0 / np.maximum(self.deg, 1.0)
        self.E = int(self.indices.size)

        dt = _index_dtype(self.N, self.E)
        self.A = sp.csr_matrix(
            (np.ones(self.E, np.float32),
             self.indices.astype(dt, copy=False),
             self.indptr.astype(dt, copy=False)),
            shape=(self.N, self.N),
        )
        maxdeg = (np.maximum.reduceat(self.deg, self.starts)
                  if self.N else np.ones(self.B, np.float32))
        self.maxdeg_b = np.maximum(maxdeg, 1.0).astype(np.float32)
        self.log_n_b = np.log1p(self.sizes.astype(np.float32))

        # Per-graph degree PERCENTILE.  deg/deg_max is NOT scale-free on
        # heavy-tailed graphs.  Measured on Barabasi-Albert, the 99th-percentile
        # vertex - a genuine hub - reads
        #     n=300: 0.475      n=5,000: 0.130      n=50,000: 0.042
        # so at n=50,000 a real hub presents the same feature value that means
        # "near-leaf" in the n<=320 training distribution, and the policy stops
        # recognising hubs exactly where hubs matter most.  A rank transform is
        # invariant to that shift.  Degree is static, so this is computed once
        # per batch rather than once per step.
        rank = np.empty(self.N, dtype=np.float32)
        for i in range(self.B):
            s = int(self.starts[i])
            e = s + int(self.sizes[i])
            d = self.deg[s:e]
            order = np.argsort(d, kind="stable")
            r = np.empty(e - s, dtype=np.float32)
            r[order] = np.arange(e - s, dtype=np.float32) / max(1.0, float(e - s - 1))
            rank[s:e] = r
        self.deg_rank = rank

        self.t: Dict[str, Any] = {}
        if build_torch and _HAS_TORCH and device is not None:
            self.build_torch(device)

    def build_torch(self, device) -> None:
        rows = np.repeat(np.arange(self.N, dtype=np.int64), self.deg.astype(np.int64))
        cols = self.indices
        ii = torch.from_numpy(np.stack([rows, cols], axis=0)).to(device)
        vals = torch.ones(self.E, dtype=torch.float32, device=device)
        A = torch.sparse_coo_tensor(ii, vals, (self.N, self.N)).coalesce()
        dr = torch.from_numpy(self.deg).to(device).clamp(min=1.0)
        gvals = (dr[ii[0]] * dr[ii[1]]).rsqrt()
        Agcn = torch.sparse_coo_tensor(ii, gvals, (self.N, self.N)).coalesce()
        self.t = {
            "A": A,
            "A_gcn": Agcn,
            "deg": dr.unsqueeze(1),
            "batch": torch.from_numpy(self.batch).to(device),
            "B": self.B,
            "device": device,
        }

    def free_torch(self) -> None:
        self.t = {}


class BatchEnv:
    """
    Vectorised constructive MDP for MTDS over a GraphBatch.

    state   : boolean selection mask over all N vertices of the block diagram
    action  : one vertex per *active* graph, restricted to A(D) (Proposition 1)
    reward  : (-1 + lambda * newly_dominated) / n_i
              = base cardinality reward + potential-based shaping with
                Phi(s) = -lambda |undominated(s)| / n.  Since Phi is a state
                potential and gamma = 1, the shaped return is the true return
                -|D_i|/n_i plus the constant lambda, so the optimal policy is
                unchanged while the per-step signal becomes dense.
    done    : every vertex of graph i has a neighbour in D_i
    """

    def __init__(self, gb: GraphBatch, shaping: float = 1.0):
        self.gb = gb
        self.shaping = float(shaping)
        self.reset()

    def reset(self) -> None:
        gb = self.gb
        self.selected = np.zeros(gb.N, dtype=bool)
        self.cover = np.zeros(gb.N, dtype=np.float32)
        self.dominated = np.zeros(gb.N, dtype=bool)
        self.gain = gb.deg.copy()
        self.n_undom = gb.sizes.astype(np.float32).copy()
        self.n_sel = np.zeros(gb.B, dtype=np.float32)
        self.done = np.zeros(gb.B, dtype=bool)
        self.steps = 0

    # ------------------------------------------------------------ dynamics --
    def _recompute(self) -> None:
        gb = self.gb
        sel = self.selected.astype(np.float32)
        self.cover = gb.A.dot(sel)
        self.dominated = self.cover > 0
        und = (~self.dominated).astype(np.float32)
        self.gain = gb.A.dot(und)
        self._und = und
        self.n_undom = np.bincount(gb.batch, weights=und, minlength=gb.B).astype(np.float32)
        self.n_sel = np.bincount(gb.batch, weights=sel, minlength=gb.B).astype(np.float32)
        self.done = self.n_undom <= 0.5

    def valid_mask(self) -> np.ndarray:
        return (self.gain > 0) & (~self.selected)

    def features(self) -> np.ndarray:
        """The 12 node descriptors consumed by the GNN (see module docstring)."""
        gb = self.gb
        if not hasattr(self, "_und"):
            self._recompute()
        b = gb.batch
        gain = self.gain
        und = self._und
        urg = gb.A.dot(und * gb.inv_deg)
        maxg = np.maximum(np.maximum.reduceat(gain, gb.starts), 1.0)
        maxu = np.maximum(np.maximum.reduceat(urg, gb.starts), _EPS)
        f = np.empty((gb.N, N_FEATURES), dtype=np.float32)
        f[:, 0] = self.selected
        f[:, 1] = self.dominated
        f[:, 2] = gain * gb.inv_deg
        f[:, 3] = gain / maxg[b]
        f[:, 4] = gb.deg / gb.maxdeg_b[b]
        f[:, 5] = np.log1p(gb.deg) / gb.log_n_b[b]
        f[:, 6] = urg / maxu[b]
        f[:, 7] = (self.n_undom / gb.sizes)[b]
        f[:, 8] = (self.n_sel / gb.sizes)[b]
        f[:, 9] = (gain > 0) & (~self.selected)
        f[:, 10] = self.cover * gb.inv_deg
        f[:, 11] = self.cover == 1
        f[:, 12] = gb.deg_rank        # scale-free degree percentile
        return f

    def apply(self, global_actions: np.ndarray) -> None:
        """Commit a set of global vertex indices (one or many per graph)."""
        if global_actions.size:
            self.selected[global_actions] = True
        self._recompute()
        self.steps += 1

    def step(self, actions_per_graph: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        One action per graph; ``-1`` means "graph already finished".
        Returns (reward[B], done[B]).
        """
        gb = self.gb
        act = np.asarray(actions_per_graph, dtype=np.int64)
        live = act >= 0
        r = np.zeros(gb.B, dtype=np.float32)
        undom_before = self.n_undom.copy()
        if live.any():
            g_idx = act[live] + gb.starts[live]
            self.selected[g_idx] = True
        self._recompute()
        if live.any():
            newly = (undom_before - self.n_undom)[live]
            r[live] = (-1.0 + self.shaping * newly) / gb.sizes[live].astype(np.float32)
        self.steps += 1
        return r, self.done.copy()

    def solution(self, i: int) -> np.ndarray:
        s = int(self.gb.starts[i])
        e = s + int(self.gb.sizes[i])
        return np.nonzero(self.selected[s:e])[0].astype(np.int64)


def features_from_mask(gb: GraphBatch, selected: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Stateless feature computation used when replaying stored transitions."""
    env = BatchEnv.__new__(BatchEnv)
    env.gb = gb
    env.selected = selected
    env._recompute()
    return env.features(), env.valid_mask()


# =========================================================================== #
# 6.  The network: sparse message passing + dueling Q head
# =========================================================================== #

if _HAS_TORCH:

    def seg_sum(src: "torch.Tensor", index: "torch.Tensor", B: int) -> "torch.Tensor":
        shape = (B,) + tuple(src.shape[1:])
        out = torch.zeros(shape, dtype=src.dtype, device=src.device)
        out.index_add_(0, index, src)
        return out

    def seg_amax(src: "torch.Tensor", index: "torch.Tensor", B: int, fill: float) -> "torch.Tensor":
        out = torch.full((B,), fill, dtype=src.dtype, device=src.device)
        out.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
        return out

    def seg_argmax(values: "torch.Tensor", index: "torch.Tensor", B: int,
                   valid: "torch.Tensor") -> "torch.Tensor":
        """Per-graph arg-max over valid entries; -1 when a graph has no action."""
        N = values.numel()
        v = values.masked_fill(~valid, float("-inf"))
        mx = seg_amax(v, index, B, float("-inf"))
        hit = valid & (v >= mx[index])
        node_ids = torch.arange(N, device=values.device, dtype=torch.long)
        cand = torch.where(hit, node_ids, torch.full_like(node_ids, N))
        out = torch.full((B,), N, dtype=torch.long, device=values.device)
        out.scatter_reduce_(0, index, cand, reduce="amin", include_self=True)
        return torch.where(out == N, torch.full_like(out, -1), out)

    class MPLayer(nn.Module):
        """
        One round of message passing using two sparse-dense products:
        an un-normalised sum (captures absolute neighbourhood mass, essential
        for a covering problem) and a symmetric GCN-normalised term (captures
        scale-free structure).  Residual + LayerNorm keeps 4-8 rounds stable.
        """

        def __init__(self, h: int, dropout: float = 0.0):
            super().__init__()
            self.msg = nn.Linear(h, h)
            self.upd = nn.Sequential(
                nn.Linear(4 * h, 2 * h), nn.ReLU(inplace=True), nn.Linear(2 * h, h)
            )
            self.norm = nn.LayerNorm(h)
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        def forward(self, h, tg):
            m = self.msg(h)
            s = torch.sparse.mm(tg["A"], m)
            gcn = torch.sparse.mm(tg["A_gcn"], m)
            mean = s / tg["deg"]
            z = self.upd(torch.cat([h, mean, gcn, s * 0.05], dim=1))
            return self.norm(h + self.drop(z))

    class TDSNet(nn.Module):
        """
        Q(s, v) with a dueling decomposition:
            Q(s,v) = V(s) + A(s,v) - mean_{u in A(D)} A(s,u).
        The context vector concatenates three pooled views of the state - all
        vertices, still-undominated vertices, and currently-legal actions -
        which is what lets a single V(s) head track "how much work is left"
        independently of graph size.
        """

        def __init__(self, in_dim: int = N_FEATURES, hidden: int = 128,
                     layers: int = 4, dropout: float = 0.0):
            super().__init__()
            self.hidden = hidden
            self.enc = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden)
            )
            self.mp = nn.ModuleList([MPLayer(hidden, dropout) for _ in range(layers)])
            ctx = 3 * hidden + 3
            self.v_head = nn.Sequential(
                nn.Linear(ctx, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1)
            )
            self.a_head = nn.Sequential(
                nn.Linear(hidden + ctx, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1)
            )
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.xavier_uniform_(mod.weight, gain=1.0)
                    nn.init.zeros_(mod.bias)

        def forward(self, x, tg):
            B, idx = tg["B"], tg["batch"]
            h = self.enc(x)
            for layer in self.mp:
                h = layer(h, tg)

            sel = x[:, 0:1]
            und = 1.0 - x[:, 1:2]
            val = x[:, 9:10]
            cnt = seg_sum(torch.ones_like(sel), idx, B).clamp(min=1.0)
            p_all = seg_sum(h, idx, B) / cnt
            c_und = seg_sum(und, idx, B).clamp(min=1.0)
            p_und = seg_sum(h * und, idx, B) / c_und
            c_val = seg_sum(val, idx, B).clamp(min=1.0)
            p_val = seg_sum(h * val, idx, B) / c_val
            frac_und = seg_sum(und, idx, B) / cnt
            frac_sel = seg_sum(sel, idx, B) / cnt
            log_n = torch.log1p(cnt) / 12.0
            ctx = torch.cat([p_all, p_und, p_val, frac_und, frac_sel, log_n], dim=1)

            V = self.v_head(ctx).squeeze(1)
            A = self.a_head(torch.cat([h, ctx[idx]], dim=1)).squeeze(1)
            valid = val.squeeze(1) > 0.5
            a_sum = seg_sum(torch.where(valid, A, torch.zeros_like(A)), idx, B)
            a_mean = a_sum / c_val.squeeze(1)
            return V[idx] + A - a_mean[idx]


# =========================================================================== #
# 7.  Prioritised n-step replay
# =========================================================================== #


@dataclass
class Transition:
    graph: Graph
    s: np.ndarray          # bool[n] selection mask at time t
    a: int                 # local vertex index
    r: float               # n-step return
    s2: np.ndarray         # bool[n] mask at time t+n
    done: bool
    nstep: int


class SumTree:
    def __init__(self, capacity: int):
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity *= 2
        self.tree = np.zeros(2 * self.capacity, dtype=np.float64)

    def set(self, idx: np.ndarray, val: np.ndarray) -> None:
        pos = np.atleast_1d(np.asarray(idx, dtype=np.int64)) + self.capacity
        val = np.atleast_1d(np.asarray(val, dtype=np.float64))
        self.tree[pos] = val                      # duplicate-safe: last write wins
        pos = np.unique(pos >> 1)
        pos = pos[pos >= 1]
        while pos.size:                           # percolate the dirty frontier up
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            pos = np.unique(pos >> 1)
            pos = pos[pos >= 1]

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def sample(self, u: np.ndarray) -> np.ndarray:
        idx = np.ones(u.shape[0], dtype=np.int64)
        u = u.copy()
        while idx[0] < self.capacity:
            left = 2 * idx
            lv = self.tree[left]
            go_right = u > lv
            u = np.where(go_right, u - lv, u)
            idx = left + go_right.astype(np.int64)
        return idx - self.capacity


class PrioritizedReplay:
    def __init__(self, capacity: int, alpha: float = 0.6, eps: float = 1e-3):
        self.capacity = capacity
        self.alpha = alpha
        self.eps = eps
        self.data: List[Optional[Transition]] = [None] * capacity
        self.tree = SumTree(capacity)
        self.pos = 0
        self.size = 0
        self.max_p = 1.0

    def push(self, tr: Transition) -> None:
        self.data[self.pos] = tr
        self.tree.set(np.array([self.pos]), np.array([self.max_p**self.alpha]))
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, k: int, beta: float) -> Tuple[List[Transition], np.ndarray, np.ndarray]:
        total = self.tree.total
        if total <= 0:
            idx = np.random.randint(0, self.size, size=k)
            return [self.data[i] for i in idx], idx, np.ones(k, np.float32)
        seg = total / k
        u = (np.arange(k) + np.random.random(k)) * seg
        idx = self.tree.sample(np.clip(u, 0, total - 1e-9))
        idx = np.clip(idx, 0, self.size - 1)
        p = self.tree.tree[idx + self.tree.capacity] / total
        p = np.maximum(p, 1e-12)
        w = (self.size * p) ** (-beta)
        w = (w / w.max()).astype(np.float32)
        return [self.data[i] for i in idx], idx, w

    def update(self, idx: np.ndarray, td: np.ndarray) -> None:
        pr = (np.abs(td) + self.eps).astype(np.float64)
        self.max_p = max(self.max_p, float(pr.max()))
        self.tree.set(idx, pr**self.alpha)

    def __len__(self) -> int:
        return self.size


# =========================================================================== #
# 8.  Inference: constructive decoding with conflict-free parallel commits
# =========================================================================== #


@dataclass
class SolveResult:
    size: int
    solution: np.ndarray
    seconds: float
    method: str
    extra: Dict[str, Any] = field(default_factory=dict)


def _conflict_free_picks(env: BatchEnv, order_local: np.ndarray, offset: int,
                         k_max: int, touched: np.ndarray) -> List[int]:
    """
    Greedily accept candidates from the Q-ordering whose undominated
    neighbourhoods are pairwise disjoint.  Disjointness guarantees that
    committing them together leaves each candidate's gain - and therefore the
    local evidence the policy used - unchanged, so a round of k commits is
    equivalent to k sequential commits *for the accepted set*.
    """
    gb = env.gb
    picks: List[int] = []
    dom = env.dominated
    for lv in order_local:
        v = int(lv) + offset
        if env.selected[v]:
            continue
        nb = gb.indices[gb.indptr[v] : gb.indptr[v + 1]]
        und = nb[~dom[nb]]
        if und.size == 0:
            continue
        if touched[und].any():
            continue
        touched[und] = True
        picks.append(v)
        if len(picks) >= k_max:
            break
    return picks


#: Node budget for one decoding batch.  Message passing materialises a few
#: [N, 4h] activations, so the number of parallel rollouts is capped to keep
#: peak memory bounded on a 16 GB T4 regardless of the requested rollout count.
DECODE_NODE_BUDGET = 200_000


def gnn_solve(
    model: "TDSNet",
    g: Graph,
    device,
    rollouts: int = 1,
    temperature: float = 0.0,
    decode_batch: int = 1,
    prune: bool = True,
    rng: Optional[np.random.Generator] = None,
    max_steps: Optional[int] = None,
) -> SolveResult:
    """
    Constructive decoding of a TDS with the learned policy.

    rollouts > 1   : independent stochastic rollouts evaluated in parallel as a
                     single block-diagonal batch (the best one is returned).
                     Rollout 0 is always decoded deterministically, so a
                     multi-rollout call can never be worse than a greedy one.
    temperature 0  : arg-max (deterministic) decoding; otherwise Gumbel top-k
                     sampling, which draws an ordered sample from the softmax
                     policy in O(n) without materialising a categorical CDF.
                     The temperature is expressed in units of the *observed
                     standard deviation of Q over the legal actions* at that
                     state.  An absolute temperature is unusable here: the
                     dueling head centres advantages, so the action gap is a
                     state-dependent fraction of the return scale, and a fixed
                     value degenerates into uniform sampling on some states and
                     into arg-max on others.
    decode_batch k : commit up to k conflict-free vertices per forward pass
                     (k = 1 reproduces exact sequential decoding, k <= 0 adapts
                     k to the number of vertices still undominated).
    """
    t0 = time.time()
    rng = rng or np.random.default_rng(0)
    model.eval()
    R = max(1, min(int(rollouts), max(1, DECODE_NODE_BUDGET // max(1, g.n))))
    gb = GraphBatch([g] * R, device=device)
    env = BatchEnv(gb)
    env._recompute()
    steps = 0
    limit = max_steps or (g.n + 5)
    adaptive = decode_batch <= 0
    touched = np.zeros(gb.N, dtype=bool)

    with torch.no_grad():
        while not env.done.all() and steps < limit:
            steps += 1
            x = torch.from_numpy(env.features()).to(device, non_blocking=True)
            q = model(x, gb.t).float().cpu().numpy()
            valid = env.valid_mask()

            if adaptive:
                k_max = int(max(1, min(512, float(env.n_undom.max()) / 40.0)))
            else:
                k_max = max(1, decode_batch)

            touched[:] = False
            commits: List[int] = []
            for i in range(R):
                if env.done[i]:
                    continue
                s = int(gb.starts[i])
                e = s + int(gb.sizes[i])
                qi = q[s:e]
                vi = valid[s:e]
                nvalid = int(vi.sum())
                if nvalid == 0:
                    continue
                score = np.where(vi, qi, -np.inf).astype(np.float64)
                if temperature > 0 and i > 0:
                    # Gumbel top-k == sampling k items without replacement from
                    # softmax(q / tau)  (Vieira 2014; Kool et al. 2019), with
                    # tau measured in units of the current Q spread.
                    spread = float(qi[vi].std())
                    tau = max(temperature, 1e-6) * (spread if spread > 1e-9 else 1.0)
                    u = rng.random(score.shape)
                    gum = -np.log(-np.log(np.clip(u, 1e-12, 1.0 - 1e-12)))
                    score = np.where(vi, qi / tau + gum, -np.inf)
                nz = int(min(max(1, k_max * 6), nvalid))
                if nz >= score.size:
                    order = np.argsort(-score)
                else:
                    order = np.argpartition(-score, nz - 1)[:nz]
                    order = order[np.argsort(-score[order])]
                commits.extend(_conflict_free_picks(env, order, s, k_max, touched))
            if not commits:
                break
            env.apply(np.asarray(commits, dtype=np.int64))

    best, best_sz = None, math.inf
    for i in range(R):
        D = env.solution(i)
        if not is_total_dominating(g, D):
            continue
        if prune:
            D = prune_redundant(g, D, rng=rng)
        if D.size < best_sz:
            best, best_sz = D, int(D.size)
    if best is None:  # decoding was truncated -> deterministic greedy repair
        sel = np.zeros(g.n, dtype=bool)
        sel[env.solution(0)] = True
        best = greedy_complete(g, sel, rng, 1.0)
        if prune:
            best = prune_redundant(g, best, rng=rng)
    gb.free_torch()
    if _HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return SolveResult(int(best.size), best, time.time() - t0, "gnn",
                       {"forward_passes": steps, "rollouts": R})


# =========================================================================== #
# 9.  Training: Double Dueling DQN with prioritised n-step replay
# =========================================================================== #


@dataclass
class TrainConfig:
    hidden: int = 128
    layers: int = 4
    lr: float = 3e-4
    batch_graphs: int = 24          # parallel environments per rollout
    learn_batch: int = 48           # transitions per gradient step
    gamma: float = 1.0              # scale-invariant return keeps this safe
    nstep: int = 3
    shaping: float = 1.0            # potential-based shaping weight (policy-invariant)
    buffer: int = 60_000
    per_alpha: float = 0.6
    per_beta0: float = 0.4
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_frac: float = 0.55          # fraction of the budget spent annealing
    tau: float = 0.01               # soft target update
    grad_clip: float = 10.0
    updates_per_round: int = 48     # ~3 replays per collected transition
    warmup_transitions: int = 3_000
    minutes: float = 20.0
    max_rounds: int = 100_000
    n_min: int = 40
    n_max: int = 220
    curriculum_frac: float = 0.6
    families: Tuple[str, ...] = ("er", "ba", "ws", "rgg", "plc", "grid")
    val_every: int = 25
    val_graphs: int = 12
    val_n: int = 150
    seed: int = 0
    multi_gpu: str = "auto"
    dropout: float = 0.0


class Trainer:
    def __init__(self, cfg: TrainConfig, dm: DeviceManager, outdir: str):
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for the learned solver")
        self.cfg = cfg
        self.dm = dm
        self.outdir = outdir
        self.rng = np.random.default_rng(cfg.seed)

        self.online = TDSNet(N_FEATURES, cfg.hidden, cfg.layers, cfg.dropout).to(dm.learner)
        self.target = TDSNet(N_FEATURES, cfg.hidden, cfg.layers, cfg.dropout).to(dm.learner)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.actor = self.online
        if dm.mode == "actor_learner":
            self.actor = TDSNet(N_FEATURES, cfg.hidden, cfg.layers, cfg.dropout).to(dm.actor)
            self.actor.load_state_dict(self.online.state_dict())
            self.actor.eval()
        # The device that inference (validation / benchmarking) must run on: it
        # follows whichever network object we hand out, not the nominal actor GPU.
        self.infer_device = dm.actor if self.actor is not self.online else dm.learner
        self.replica = None
        if dm.mode == "data_parallel":
            self.replica = TDSNet(N_FEATURES, cfg.hidden, cfg.layers, cfg.dropout).to(dm.replicas[1])
            self.replica.load_state_dict(self.online.state_dict())
            self.replica_target = TDSNet(N_FEATURES, cfg.hidden, cfg.layers, cfg.dropout).to(dm.replicas[1])
            self.replica_target.load_state_dict(self.online.state_dict())

        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.buf = PrioritizedReplay(cfg.buffer, cfg.per_alpha)
        self.history: Dict[str, List[float]] = {
            "round": [], "loss": [], "eps": [], "val_ratio": [], "val_size": [],
            "val_round": [], "q_mean": [], "transitions": [],
        }
        self.best_val = math.inf
        self.best_state = None
        self.val_graphs = self._make_validation()
        self.total_transitions = 0
        self.updates = 0

    # -------------------------------------------------------------- helpers --
    def _make_validation(self) -> List[Tuple[Graph, int]]:
        """
        Validation set used for model selection.  Every fourth graph is drawn
        5x larger than the training distribution: selecting a checkpoint purely
        on in-distribution quality is how a policy that has silently stopped
        transferring to large graphs still gets picked as "best".
        """
        out = []
        vr = np.random.default_rng(12345)
        fams = list(self.cfg.families)
        for i in range(self.cfg.val_graphs):
            fam = fams[i % len(fams)]
            scale = 5.0 if (i % 4 == 3) else 1.0
            n = int(self.cfg.val_n * scale * (0.7 + 0.6 * vr.random()))
            g = make_graph(fam, n, seed=90000 + i)
            gd = greedy_mtds(g, rng=np.random.default_rng(i))
            out.append((g, int(gd.size)))
        return out

    def _sample_graphs(self, k: int, progress: float) -> List[Graph]:
        c = self.cfg
        hi = c.n_min + (c.n_max - c.n_min) * min(1.0, progress / max(1e-6, c.curriculum_frac))
        gs = []
        for _ in range(k):
            fam = c.families[int(self.rng.integers(0, len(c.families)))]
            n = int(self.rng.integers(c.n_min, max(c.n_min + 1, int(hi) + 1)))
            g = make_graph(fam, n, seed=int(self.rng.integers(0, 2**31 - 1)))
            gs.append(g)
        return gs

    def _sync_actor(self) -> None:
        if self.actor is not self.online:
            sd = {k: v.detach().to(self.dm.actor) for k, v in self.online.state_dict().items()}
            self.actor.load_state_dict(sd)

    def _soft_update(self) -> None:
        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.mul_(1 - self.cfg.tau).add_(op, alpha=self.cfg.tau)
            for tb, ob in zip(self.target.buffers(), self.online.buffers()):
                tb.copy_(ob)

    # ------------------------------------------------------------- rollouts --
    def collect(self, progress: float, eps: float) -> int:
        """Run one full batch of episodes on the actor device; store n-step
        transitions.  Episodes are short (|D| steps) so full-episode collection
        keeps the n-step returns exact and bias-free."""
        cfg = self.cfg
        graphs = self._sample_graphs(cfg.batch_graphs, progress)
        gb = GraphBatch(graphs, device=self.dm.actor)
        env = BatchEnv(gb, shaping=cfg.shaping)
        env._recompute()
        B = gb.B
        traj: List[List[Tuple[np.ndarray, int, float]]] = [[] for _ in range(B)]
        finished = np.zeros(B, dtype=bool)
        max_steps = int(max(gb.sizes)) + 5

        for _ in range(max_steps):
            if env.done.all():
                break
            mask_before = env.selected.copy()
            x = torch.from_numpy(env.features()).to(self.dm.actor, non_blocking=True)
            with torch.no_grad():
                q = self.actor(x, gb.t).float().cpu().numpy()
            valid = env.valid_mask()
            actions = np.full(B, -1, dtype=np.int64)
            for i in range(B):
                if env.done[i]:
                    continue
                s, e = int(gb.starts[i]), int(gb.starts[i]) + int(gb.sizes[i])
                vi = valid[s:e]
                if not vi.any():
                    continue
                if self.rng.random() < eps:
                    cand = np.nonzero(vi)[0]
                    actions[i] = int(cand[self.rng.integers(0, cand.size)])
                else:
                    qi = np.where(vi, q[s:e], -np.inf)
                    actions[i] = int(np.argmax(qi))
            r, done = env.step(actions)
            for i in range(B):
                if actions[i] < 0 or finished[i]:
                    continue
                s, e = int(gb.starts[i]), int(gb.starts[i]) + int(gb.sizes[i])
                traj[i].append((mask_before[s:e].copy(), int(actions[i]), float(r[i])))
                if done[i]:
                    finished[i] = True

        pushed = 0
        for i in range(B):
            T = traj[i]
            if not T:
                continue
            s, e = int(gb.starts[i]), int(gb.starts[i]) + int(gb.sizes[i])
            masks = [t[0] for t in T] + [env.selected[s:e].copy()]
            for t in range(len(T)):
                nsteps = min(cfg.nstep, len(T) - t)
                R = 0.0
                for j in range(nsteps):
                    R += (cfg.gamma**j) * T[t + j][2]
                t2 = t + nsteps
                self.buf.push(
                    Transition(graphs[i], masks[t], T[t][1], R, masks[t2],
                               bool(t2 >= len(T)), nsteps)
                )
                pushed += 1
        gb.free_torch()
        self.total_transitions += pushed
        return pushed

    # --------------------------------------------------------------- learner --
    def _td_batch(self, batch: List[Transition], net, tgt, device):
        graphs = [t.graph for t in batch]
        gb = GraphBatch(graphs, device=device)
        B = gb.B
        sel_s = np.concatenate([t.s for t in batch])
        sel_2 = np.concatenate([t.s2 for t in batch])
        fs, _ = features_from_mask(gb, sel_s)
        f2, v2 = features_from_mask(gb, sel_2)

        xs = torch.from_numpy(fs).to(device)
        x2 = torch.from_numpy(f2).to(device)
        aidx = torch.from_numpy(
            np.asarray([t.a for t in batch], dtype=np.int64) + gb.starts
        ).to(device)
        rew = torch.tensor([t.r for t in batch], dtype=torch.float32, device=device)
        dn = torch.tensor([float(t.done) for t in batch], dtype=torch.float32, device=device)
        gpow = torch.tensor([self.cfg.gamma**t.nstep for t in batch],
                            dtype=torch.float32, device=device)
        valid2 = torch.from_numpy(v2).to(device)

        q_all = net(xs, gb.t)
        q_sa = q_all.gather(0, aidx)

        with torch.no_grad():
            q_next_online = net(x2, gb.t)
            astar = seg_argmax(q_next_online, gb.t["batch"], B, valid2)
            q_next_target = tgt(x2, gb.t)
            safe = astar.clamp(min=0)
            q_star = q_next_target.gather(0, safe)
            q_star = torch.where(astar >= 0, q_star, torch.zeros_like(q_star))
            y = rew + gpow * (1.0 - dn) * q_star
        gb.free_torch()
        return q_sa, y

    def learn(self, beta: float) -> Optional[float]:
        cfg = self.cfg
        if len(self.buf) < max(cfg.warmup_transitions, cfg.learn_batch * 2):
            return None
        batch, idx, w = self.buf.sample(cfg.learn_batch, beta)

        if self.dm.mode == "data_parallel" and self.replica is not None:
            try:
                return self._learn_data_parallel(batch, idx, w)
            except Exception as exc:  # pragma: no cover
                log(f"data-parallel step failed ({exc}); falling back to single GPU", "WARN")
                self.dm.mode = "single"
                self.replica = None

        q_sa, y = self._td_batch(batch, self.online, self.target, self.dm.learner)
        wt = torch.from_numpy(w).to(self.dm.learner)
        td = q_sa - y
        loss = (wt * F.smooth_l1_loss(q_sa, y, reduction="none", beta=0.05)).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.opt.step()
        self.buf.update(idx, td.detach().abs().cpu().numpy())
        self._soft_update()
        self.updates += 1
        self._last_q = float(q_sa.mean().item())
        return float(loss.item())

    def _learn_data_parallel(self, batch, idx, w) -> float:
        """Manual two-way data parallelism: each GPU owns half the transition
        batch; gradients are summed on cuda:0 and the replica is refreshed."""
        half = len(batch) // 2
        parts = [(batch[:half], idx[:half], w[:half], self.dm.replicas[0], self.online, self.target),
                 (batch[half:], idx[half:], w[half:], self.dm.replicas[1], self.replica, self.replica_target)]
        self.opt.zero_grad(set_to_none=True)
        self.replica.zero_grad(set_to_none=True)
        tds, losses, qs = [], [], []
        for bt, ii, ww, dev, net, tgt in parts:
            if not bt:
                continue
            q_sa, y = self._td_batch(bt, net, tgt, dev)
            wt = torch.from_numpy(ww).to(dev)
            td = q_sa - y
            loss = (wt * F.smooth_l1_loss(q_sa, y, reduction="none", beta=0.05)).mean() * 0.5
            loss.backward()
            tds.append((ii, td.detach().abs().cpu().numpy()))
            losses.append(float(loss.item()))
            qs.append(float(q_sa.mean().item()))
        with torch.no_grad():
            for p_main, p_rep in zip(self.online.parameters(), self.replica.parameters()):
                if p_rep.grad is not None:
                    g = p_rep.grad.to(self.dm.learner)
                    p_main.grad = g if p_main.grad is None else p_main.grad + g
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.opt.step()
        with torch.no_grad():
            sd = {k: v.detach().to(self.dm.replicas[1]) for k, v in self.online.state_dict().items()}
            self.replica.load_state_dict(sd)
        self._soft_update()
        with torch.no_grad():
            sdt = {k: v.detach().to(self.dm.replicas[1]) for k, v in self.target.state_dict().items()}
            self.replica_target.load_state_dict(sdt)
        for ii, t in tds:
            self.buf.update(ii, t)
        self.updates += 1
        self._last_q = float(np.mean(qs)) if qs else 0.0
        return float(np.sum(losses))

    # ------------------------------------------------------------ validation --
    def validate(self) -> Tuple[float, float]:
        net = self.actor
        dev = self.infer_device
        self._sync_actor()
        sizes, ratios = [], []
        for g, gd in self.val_graphs:
            # Adaptive (conflict-free) decoding: matches how the policy is
            # actually deployed at benchmark time, and keeps the larger
            # validation graphs cheap enough to score every val_every rounds.
            res = gnn_solve(net, g, dev, rollouts=1, temperature=0.0,
                            decode_batch=0, prune=True)
            sizes.append(res.size)
            ratios.append(res.size / max(1, gd))
        return float(np.mean(sizes)), float(np.mean(ratios))

    # ------------------------------------------------------------------ loop --
    def train(self) -> "TDSNet":
        cfg = self.cfg
        t_end = time.time() + cfg.minutes * 60.0
        t_start = time.time()
        banner(f"TRAINING  (budget {cfg.minutes:.0f} min)  |  {self.dm.describe()}")
        log(f"config: {json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()})}")
        n_params = sum(p.numel() for p in self.online.parameters())
        log(f"network: {cfg.layers} MP layers, hidden {cfg.hidden}, {n_params:,} parameters")

        rnd = 0
        self._last_q = 0.0
        loss_window: deque = deque(maxlen=50)
        while time.time() < t_end and rnd < cfg.max_rounds:
            rnd += 1
            progress = min(1.0, (time.time() - t_start) / (cfg.minutes * 60.0))
            eps = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * min(
                1.0, progress / max(1e-6, cfg.eps_frac)
            )
            beta = cfg.per_beta0 + (1.0 - cfg.per_beta0) * progress

            self.collect(progress, eps)
            losses = []
            for _ in range(cfg.updates_per_round):
                l = self.learn(beta)
                if l is not None:
                    losses.append(l)
            if losses:
                loss_window.append(float(np.mean(losses)))
                self.history["round"].append(rnd)
                self.history["loss"].append(float(np.mean(losses)))
                self.history["eps"].append(eps)
                self.history["q_mean"].append(self._last_q)
                self.history["transitions"].append(self.total_transitions)
            if rnd % 5 == 0:
                self._sync_actor()

            if rnd % cfg.val_every == 0 and len(self.buf) >= cfg.warmup_transitions:
                vs, vr = self.validate()
                self.history["val_round"].append(rnd)
                self.history["val_size"].append(vs)
                self.history["val_ratio"].append(vr)
                flag = ""
                if vr < self.best_val:
                    self.best_val = vr
                    self.best_state = {k: v.detach().cpu().clone()
                                       for k, v in self.online.state_dict().items()}
                    flag = "  <-- best"
                log(
                    f"round {rnd:5d} | eps {eps:.3f} | loss {np.mean(loss_window):.5f} "
                    f"| Q {self._last_q:+.3f} | buffer {len(self.buf):6d} "
                    f"| val |D|/|D_greedy| {vr:.4f} (|D|={vs:.1f}){flag}"
                )

        if self.best_state is not None:
            self.online.load_state_dict(self.best_state)
        self._sync_actor()
        log(f"training finished: {rnd} rounds, {self.updates} gradient steps, "
            f"{self.total_transitions:,} transitions, best val ratio {self.best_val:.4f}")
        return self.online

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.online.state_dict(),
                "cfg": asdict(self.cfg),
                "history": self.history,
                "best_val": self.best_val,
                "n_features": N_FEATURES,
            },
            path,
        )
        log(f"checkpoint written -> {path}")


def load_model(path: str, device) -> Tuple["TDSNet", dict]:
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only kwarg
        ck = torch.load(path, map_location="cpu")
    cfg = ck.get("cfg", {})
    net = TDSNet(ck.get("n_features", N_FEATURES), cfg.get("hidden", 128),
                 cfg.get("layers", 4), 0.0)
    net.load_state_dict(ck["state_dict"])
    net.to(device).eval()
    return net, ck


# =========================================================================== #
# 10.  Benchmark harness
# =========================================================================== #


@dataclass
class BenchConfig:
    families: Tuple[str, ...] = ("er", "ba", "ws", "rgg", "plc", "grid", "tri", "hex")
    sizes: Tuple[int, ...] = (200, 500, 1000, 2000, 5000, 10000)
    seeds: Tuple[int, ...] = (0, 1, 2)
    exact_max_n: int = 200
    exact_time: float = 60.0
    lp_max_n: int = 20000
    lp_time: float = 180.0
    ls_seconds: float = 5.0
    gnn_rollouts: int = 4
    gnn_temperature: float = 0.15
    decode_batch: int = 0            # 0 = adaptive
    run_ls: bool = True
    run_exact: bool = True
    run_lp: bool = True
    warm_start_exact: bool = True
    threads: int = max(1, (os.cpu_count() or 4))


def benchmark_instance(
    g: Graph, net, device, bc: BenchConfig, seed: int, n_target: Optional[int] = None
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    base = {
        "instance": g.name,
        "family": g.meta.get("family", "?"),
        "n": g.n,
        # Lattices cannot realise an arbitrary n (a 200-vertex square grid is
        # really 196), so plots and tables aggregate on the *requested* size.
        "n_target": int(n_target if n_target is not None else g.n),
        "m": g.m,
        "avg_deg": 2.0 * g.m / max(1, g.n),
    }

    def add(method: str, size: Optional[int], secs: float, D: Optional[np.ndarray],
            status: str = "OK", extra: Optional[dict] = None):
        ok = bool(D is not None and is_total_dominating(g, D))
        rows.append({**base, "method": method, "size": size, "seconds": secs,
                     "feasible": ok, "status": status,
                     # Preserve the actual solution so every reported row can be audited.
                     "selected_vertices": (json.dumps(sorted(map(int, np.asarray(D).reshape(-1).tolist())))
                                           if D is not None else ""),
                     **(extra or {})})

    # ---- (B) greedy ------------------------------------------------------- #
    t0 = time.time()
    Dg = greedy_mtds(g, rng=rng, prune=True)
    tg = time.time() - t0
    verify_or_raise(g, Dg, "Greedy")
    add("Greedy", int(Dg.size), tg, Dg)

    # ---- (B') greedy + iterated local search ------------------------------ #
    Dgl = Dg
    if bc.run_ls and bc.ls_seconds > 0:
        t0 = time.time()
        Dgl = iterated_local_search(g, Dg, bc.ls_seconds, rng)
        verify_or_raise(g, Dgl, "Greedy+ILS")
        add("Greedy+ILS", int(Dgl.size), tg + (time.time() - t0), Dgl)

    # ---- (C) learned constructive policy ---------------------------------- #
    Dn = None
    if net is not None:
        # End-to-end policy timer includes deterministic decoding and any sampled
        # rollouts used to choose the incumbent passed to ILS.
        t_policy = time.time()
        t0 = time.time()
        res = gnn_solve(net, g, device, rollouts=1, temperature=0.0,
                        decode_batch=bc.decode_batch, prune=True, rng=rng)
        verify_or_raise(g, res.solution, "GNN-RL")
        add("GNN-RL", res.size, time.time() - t0, res.solution,
            extra={"forward_passes": res.extra.get("forward_passes")})
        Dn = res.solution

        if bc.gnn_rollouts > 1:
            t0 = time.time()
            res2 = gnn_solve(net, g, device, rollouts=bc.gnn_rollouts,
                             temperature=bc.gnn_temperature,
                             decode_batch=bc.decode_batch, prune=True, rng=rng)
            cand = res2.solution if res2.size < res.size else res.solution
            verify_or_raise(g, cand, "GNN-RL (sampled)")
            # Stable column name; the *effective* rollout count (which the node
            # budget may cap on very large graphs) is recorded as a field.
            add("GNN-RL (sampled)", int(cand.size), time.time() - t0, cand,
                extra={"rollouts": res2.extra.get("rollouts")})
            if cand.size < Dn.size:
                Dn = cand

        if bc.run_ls and bc.ls_seconds > 0:
            Dnl = iterated_local_search(g, Dn, bc.ls_seconds, rng)
            verify_or_raise(g, Dnl, "GNN-RL+ILS")
            # Comparable runtime must include GNN construction + sampled selection
            # + local search, not just the final ILS phase.
            add("GNN-RL+ILS", int(Dnl.size), time.time() - t_policy, Dnl)

    # ---- lower bound ------------------------------------------------------ #
    if bc.run_lp and g.n <= bc.lp_max_n:
        lb, st, dt = lp_lower_bound(g, bc.lp_time, bc.lp_max_n)
        rows.append({**base, "method": "LP-LB", "size": certified_lb(lb),
                     "seconds": dt, "feasible": True, "status": st, "lp_value": lb})

    # ---- (A) exact -------------------------------------------------------- #
    if bc.run_exact and g.n <= bc.exact_max_n:
        hint = Dn if (bc.warm_start_exact and Dn is not None) else Dg
        er = exact_mtds(g, bc.exact_time, bc.threads, warm_start=hint)
        add("Exact-ILP", er.size, er.seconds, er.solution, er.status,
            extra={"lower_bound": er.lower_bound, "solver": er.solver,
                   "kernel_vars": er.n_vars, "kernel_cons": er.n_cons,
                   **{f"red_{k}": v for k, v in er.reductions.items()}})
    return rows


def run_benchmark(net, device, bc: BenchConfig, outdir: str) -> List[Dict[str, Any]]:
    banner("BENCHMARK")
    rows: List[Dict[str, Any]] = []
    total = len(bc.families) * len(bc.sizes) * len(bc.seeds)
    k = 0
    for fam in bc.families:
        for n in bc.sizes:
            for seed in bc.seeds:
                k += 1
                try:
                    t0 = time.time()
                    g = make_graph(fam, n, seed=seed * 1000 + n)
                    got = benchmark_instance(g, net, device, bc, seed, n_target=n)
                    rows.extend(got)
                    summary = {r["method"]: r["size"] for r in got}
                    log(f"[{k:3d}/{total}] {fam:<8} n={g.n:<6} m={g.m:<8} "
                        f"({time.time()-t0:6.1f}s) {summary}")
                except Exception as exc:
                    log(f"[{k:3d}/{total}] {fam} n={n} seed={seed} FAILED: "
                        f"{type(exc).__name__}: {exc}", "ERROR")
                _flush_rows(rows, outdir)
    return rows


def _flush_rows(rows: List[Dict[str, Any]], outdir: str) -> None:
    path = os.path.join(outdir, "results_raw.csv")
    if _HAS_PANDAS:
        pd.DataFrame(rows).to_csv(path, index=False)
    else:  # pragma: no cover
        import csv

        if not rows:
            return
        keys = sorted({k for r in rows for k in r})
        with open(path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)


# =========================================================================== #
# 11.  Analysis: tables, statistics, figures
# =========================================================================== #

# Palette: validated categorical slots (light surface #fcfcfb).  Hue encodes the
# *method family*; line style encodes the variant, so a filter that drops a
# variant never repaints the survivors.
PALETTE = {
    "GNN-RL": "#2a78d6",
    "GNN-RL (sampled)": "#2a78d6",
    "GNN-RL+ILS": "#2a78d6",
    "Greedy": "#eb6834",
    "Greedy+ILS": "#eb6834",
    "Exact-ILP": "#008300",
    "LP-LB": "#898781",
}
DASH = {
    "GNN-RL": "-", "GNN-RL (sampled)": "--", "GNN-RL+ILS": ":",
    "Greedy": "-", "Greedy+ILS": "--",
    "Exact-ILP": "-", "LP-LB": "--",
}
MARKER = {
    "GNN-RL": "o", "GNN-RL (sampled)": "D", "GNN-RL+ILS": "v",
    "Greedy": "s", "Greedy+ILS": "P",
    "Exact-ILP": "^", "LP-LB": "",
}
# Bars cannot carry a line style, so the within-family variant is encoded with
# the texture channel instead - which doubles as the CVD / print fallback.
HATCH = {
    "GNN-RL": "", "GNN-RL (sampled)": "///", "GNN-RL+ILS": "xxx",
    "Greedy": "", "Greedy+ILS": "///",
    "Exact-ILP": "", "LP-LB": "",
}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb"}

PRIMARY_ORDER = ["LP-LB", "Exact-ILP", "Greedy", "Greedy+ILS",
                 "GNN-RL", "GNN-RL (sampled)", "GNN-RL+ILS"]


def _style_axes(ax) -> None:
    ax.set_facecolor(INK["surface"])
    ax.grid(True, which="major", color=INK["grid"], linewidth=0.8, alpha=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK["axis"])
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK["muted"], labelsize=8, length=3, width=0.8)
    ax.xaxis.label.set_color(INK["secondary"])
    ax.yaxis.label.set_color(INK["secondary"])
    ax.title.set_color(INK["primary"])


def make_figures(rows: List[Dict[str, Any]], history: Optional[dict], outdir: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        log(f"matplotlib unavailable ({exc}); skipping figures", "WARN")
        return
    if not _HAS_PANDAS or not rows:
        return

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "figure.facecolor": INK["surface"],
        "savefig.facecolor": INK["surface"],
        "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "figure.dpi": 140,
    })
    df = pd.DataFrame(rows)
    df = df[df["size"].notna()]
    if "n_target" not in df.columns:
        df["n_target"] = df["n"]
    figdir = os.path.join(outdir, "figures")
    os.makedirs(figdir, exist_ok=True)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(figdir, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
        plt.close(fig)
        log(f"figure -> figures/{name}.png")

    methods = [m for m in PRIMARY_ORDER if m in set(df["method"])]
    fams = [f for f in df["family"].unique()]

    _int_fmt = matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{int(round(v)):,}" if v >= 1 else f"{v:g}")

    def plain_log_ticks(ax, values, axis="x"):
        """
        Keep the log scale (so the growth exponent is readable as a slope) but
        label it with plain integers.  When no explicit tick set is given, place
        ticks at 1/2/3/5 x each decade - a bare LogLocator leaves a sub-decade
        range with a single labelled tick.
        """
        tk = ax.xaxis if axis == "x" else ax.yaxis
        if values is not None:
            (ax.set_xticks if axis == "x" else ax.set_yticks)(list(values))
        else:
            tk.set_major_locator(matplotlib.ticker.LogLocator(
                base=10.0, subs=(1.0, 2.0, 3.0, 5.0), numticks=15))
        tk.set_major_formatter(_int_fmt)
        tk.set_minor_formatter(matplotlib.ticker.NullFormatter())

    # ---- Figure 1: solution size vs n, faceted by graph family ------------- #
    ncols = min(4, max(1, len(fams)))
    nrows = int(math.ceil(len(fams) / ncols))
    legend_rows = int(math.ceil(len(methods) / min(4, max(1, len(methods)))))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 2.8 * nrows + 0.55 * legend_rows),
                             squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    all_n = sorted(df["n_target"].unique())
    for i, fam in enumerate(fams):
        r, c = i // ncols, i % ncols
        ax = axes[r][c]
        ax.set_visible(True)
        _style_axes(ax)
        sub = df[df["family"] == fam]
        for meth in methods:
            s = sub[sub["method"] == meth].groupby("n_target")["size"].mean().sort_index()
            if s.empty:
                continue
            ax.plot(s.index, s.values, DASH.get(meth, "-"), color=PALETTE.get(meth, "#4a3aa7"),
                    marker=MARKER.get(meth, "o"), markersize=4.5, linewidth=2.0,
                    markeredgecolor=INK["surface"], markeredgewidth=1.0, label=meth)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(FAMILY_LABEL.get(fam, fam))
        ticks = sorted(sub["n_target"].unique()) or all_n
        plain_log_ticks(ax, ticks, "x")
        plain_log_ticks(ax, None, "y")
        ax.tick_params(axis="x", labelrotation=30)
        if r == nrows - 1 or not axes[r + 1][c].get_visible():
            ax.set_xlabel("vertices $n$")
        if c == 0:
            ax.set_ylabel(r"$|D|$")
    seen: Dict[str, Any] = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    ordered = [(seen[m], m) for m in methods if m in seen]
    # Reserve the bottom strip for the legend *before* laying out, otherwise
    # tight_layout ignores the figure-level legend and it lands on the x labels.
    bottom = 0.04 + 0.055 * legend_rows
    fig.tight_layout(rect=(0.0, bottom, 1.0, 0.95))
    if ordered:
        fig.legend([h for h, _ in ordered], [l for _, l in ordered], loc="lower center",
                   ncol=min(len(ordered), 4), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Total dominating set size vs. instance size", color=INK["primary"], y=0.99)
    save(fig, "fig1_solution_size")

    # ---- Figure 2: quality relative to the greedy baseline ---------------- #
    piv = df.pivot_table(index=["family", "n_target", "instance"], columns="method",
                         values="size", aggfunc="mean")
    if "Greedy" in piv.columns:
        rel = piv.div(piv["Greedy"], axis=0)
        comp = [m for m in methods if m not in ("Greedy", "LP-LB")]
        if comp:
            fig, ax = plt.subplots(figsize=(1.35 * max(4, len(comp)) + 2.5, 3.4))
            _style_axes(ax)
            data = [rel[m].dropna().values for m in comp]
            bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                            medianprops=dict(color=INK["primary"], linewidth=1.6),
                            whiskerprops=dict(color=INK["axis"]),
                            capprops=dict(color=INK["axis"]),
                            flierprops=dict(marker="o", markersize=3,
                                            markerfacecolor=INK["muted"],
                                            markeredgecolor="none", alpha=0.5))
            for patch, m in zip(bp["boxes"], comp):
                patch.set_facecolor(PALETTE.get(m, "#4a3aa7"))
                patch.set_alpha(0.30)
                patch.set_edgecolor(PALETTE.get(m, "#4a3aa7"))
                patch.set_linewidth(1.6)
            ax.axhline(1.0, color=INK["muted"], linewidth=1.4, linestyle="--")
            ax.text(len(comp) + 0.45, 1.0, "greedy\nparity", color=INK["muted"],
                    fontsize=7.5, va="center")
            ax.set_xticks(range(1, len(comp) + 1))
            ax.set_xticklabels(comp, rotation=12)
            ax.set_ylabel(r"$|D|\;/\;|D_{\mathrm{greedy}}|$")
            ax.set_title("Solution quality relative to the greedy baseline (lower is better)")
            fig.tight_layout()
            save(fig, "fig2_relative_quality")

    # ---- Figure 3: runtime scaling ---------------------------------------- #
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    _style_axes(ax)
    for meth in methods:
        s = df[df["method"] == meth].groupby("n_target")["seconds"].median().sort_index()
        if s.empty:
            continue
        ax.plot(s.index, np.maximum(s.values, 1e-4), DASH.get(meth, "-"),
                color=PALETTE.get(meth, "#4a3aa7"), marker=MARKER.get(meth, "o"),
                markersize=4.5, linewidth=2.0, markeredgecolor=INK["surface"],
                markeredgewidth=1.0, label=meth)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, all_n, "x")
    ax.tick_params(axis="x", labelrotation=30)
    ax.set_xlabel("vertices $n$")
    ax.set_ylabel("wall-clock seconds (median)")
    ax.set_title("Runtime scaling")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, "fig3_runtime")

    # ---- Figure 4: certified optimality gap vs the LP lower bound ---------- #
    if "LP-LB" in piv.columns:
        gap = piv.copy()
        for m in methods:
            if m in gap.columns and m != "LP-LB":
                gap[m] = 100.0 * (gap[m] - gap["LP-LB"]) / gap["LP-LB"]
        comp = [m for m in methods if m not in ("LP-LB",) and m in gap.columns]
        gg = gap.reset_index().groupby("family")[comp].mean()
        if not gg.empty:
            fig, ax = plt.subplots(figsize=(max(6.0, 1.15 * len(gg.index) + 2.5), 3.6))
            _style_axes(ax)
            xs = np.arange(len(gg.index))
            w = 0.78 / max(1, len(comp))
            for j, m in enumerate(comp):
                col = PALETTE.get(m, "#4a3aa7")
                ax.bar(xs + j * w - 0.39 + w / 2, gg[m].values, width=w * 0.92,
                       color=col, label=m, hatch=HATCH.get(m, ""),
                       edgecolor=INK["surface"], linewidth=1.2)
            ax.set_xticks(xs)
            ax.set_xticklabels([FAMILY_LABEL.get(f, f) for f in gg.index], rotation=18, ha="right")
            ax.set_ylabel("excess over LP lower bound (%)")
            top = float(np.nanmax(gg[comp].values)) if len(comp) else 1.0
            ax.set_ylim(0, top * 1.08)
            # Legend above the plot area: with 8 families the tallest bar always
            # ends up under an in-axes legend.  The title is then padded clear of
            # however many rows the legend actually wrapped onto.
            lg_rows = int(math.ceil(len(comp) / min(4, max(1, len(comp)))))
            ax.legend(frameon=False, ncol=min(4, len(comp)), loc="lower center",
                      bbox_to_anchor=(0.5, 1.01), borderaxespad=0.0)
            ax.set_title("Certified optimality gap (lower is better)",
                         pad=14 + 17 * lg_rows)
            fig.tight_layout()
            save(fig, "fig4_lp_gap")

    # ---- Figure 5: training curves ---------------------------------------- #
    if history and history.get("loss"):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
        _style_axes(axes[0])
        _style_axes(axes[1])
        r = np.asarray(history["round"], dtype=float)
        l = np.asarray(history["loss"], dtype=float)
        k = max(1, len(l) // 120)
        axes[0].plot(r, l, color=PALETTE["GNN-RL"], linewidth=0.8, alpha=0.25)
        if len(l) > k:
            sm = np.convolve(l, np.ones(k) / k, mode="valid")
            axes[0].plot(r[k - 1 :], sm, color=PALETTE["GNN-RL"], linewidth=2.0)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("training round")
        axes[0].set_ylabel("Huber TD loss")
        axes[0].set_title("DDQN temporal-difference loss")
        if history.get("val_ratio"):
            axes[1].plot(history["val_round"], history["val_ratio"],
                         color=PALETTE["GNN-RL"], marker="o", markersize=3.5,
                         linewidth=2.0, markeredgecolor=INK["surface"], markeredgewidth=0.8)
            axes[1].axhline(1.0, color=INK["muted"], linestyle="--", linewidth=1.4)
            axes[1].text(max(history["val_round"]) * 0.98, 1.0, " greedy parity",
                         color=INK["muted"], fontsize=7.5, va="bottom", ha="right")
            axes[1].set_xlabel("training round")
            axes[1].set_ylabel(r"$|D|/|D_{\mathrm{greedy}}|$ (validation)")
            axes[1].set_title("Zero-shot validation quality")
        fig.tight_layout()
        save(fig, "fig5_training")


def make_tables(rows: List[Dict[str, Any]], outdir: str) -> Optional["pd.DataFrame"]:
    if not _HAS_PANDAS or not rows:
        return None
    df = pd.DataFrame(rows)
    if "n_target" not in df.columns:
        df["n_target"] = df["n"]
    df.to_csv(os.path.join(outdir, "results_raw.csv"), index=False)
    ok = df[df["size"].notna()].copy()

    piv = ok.pivot_table(index=["family", "n_target", "instance"], columns="method",
                         values="size", aggfunc="mean")
    tpv = ok.pivot_table(index=["family", "n_target", "instance"], columns="method",
                         values="seconds", aggfunc="mean")

    agg = piv.groupby(level=["family", "n_target"]).mean()
    tagg = tpv.groupby(level=["family", "n_target"]).mean()
    agg.to_csv(os.path.join(outdir, "table_sizes.csv"))
    tagg.to_csv(os.path.join(outdir, "table_times.csv"))

    # The single file to download: one row per instance, one column per method.
    wide = piv.reset_index()
    wide.to_csv(os.path.join(outdir, "results.csv"), index=False)
    log(f"results.csv written ({len(wide)} instances x {len(piv.columns)} methods)")

    # ---------------------------------------------------------- LaTeX table --
    methods = [m for m in PRIMARY_ORDER if m in agg.columns]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Minimum total dominating set: mean cardinality $|D|$ (lower is better) "
        r"over independent instances. \textbf{Bold} marks the best heuristic per row; "
        r"\textsc{LP-LB} is a certified lower bound on $\gamma_t(G)$.}",
        r"\label{tab:main}",
        r"\small",
        r"\begin{tabular}{ll" + "r" * len(methods) + "}",
        r"\toprule",
        "Family & $n$ & " + " & ".join(m.replace("_", r"\_") for m in methods) + r" \\",
        r"\midrule",
    ]
    heur = [m for m in methods if m not in ("LP-LB",)]
    for (fam, n), row in agg.iterrows():
        vals = []
        finite = {m: row[m] for m in heur if m in row and row[m] == row[m]}
        best = min(finite.values()) if finite else None
        for m in methods:
            v = row.get(m, float("nan"))
            if v != v:
                vals.append("--")
            elif best is not None and m in finite and abs(v - best) < 1e-9:
                vals.append(r"\textbf{" + f"{v:.1f}" + "}")
            else:
                vals.append(f"{v:.1f}")
        lines.append(f"{FAMILY_LABEL.get(fam, fam)} & {int(n)} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    lines += [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Wall-clock runtime in seconds (mean).}", r"\label{tab:time}",
        r"\small", r"\begin{tabular}{ll" + "r" * len(methods) + "}", r"\toprule",
        "Family & $n$ & " + " & ".join(m.replace("_", r"\_") for m in methods) + r" \\",
        r"\midrule",
    ]
    for (fam, n), row in tagg.iterrows():
        vals = [("--" if (m not in row or row[m] != row[m]) else f"{row[m]:.3f}") for m in methods]
        lines.append(f"{FAMILY_LABEL.get(fam, fam)} & {int(n)} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    with open(os.path.join(outdir, "tables.tex"), "w") as fh:
        fh.write("\n".join(lines))
    log("LaTeX tables -> tables.tex")

    # ------------------------------------------------------------ summaries --
    banner("SUMMARY")
    if "Greedy" in piv.columns:
        rel = piv.div(piv["Greedy"], axis=0)
        for m in methods:
            if m == "Greedy":
                continue
            s = rel[m].dropna()
            if s.empty:
                continue
            wins = int((piv[m] < piv["Greedy"]).sum())
            ties = int((piv[m] == piv["Greedy"]).sum())
            losses = int((piv[m] > piv["Greedy"]).sum())
            log(f"{m:<14} vs Greedy : mean ratio {s.mean():.4f} "
                f"| median {s.median():.4f} | W/T/L = {wins}/{ties}/{losses}")

    if "LP-LB" in piv.columns:
        for m in methods:
            if m == "LP-LB":
                continue
            both = piv[[m, "LP-LB"]].dropna()
            if both.empty:
                continue
            gap = 100.0 * (both[m] - both["LP-LB"]) / both["LP-LB"]
            log(f"{m:<14} vs LP-LB  : mean gap {gap.mean():6.2f}%  max {gap.max():6.2f}%")

    if "Exact-ILP" in piv.columns:
        for m in methods:
            if m == "Exact-ILP":
                continue
            both = piv[[m, "Exact-ILP"]].dropna()
            if both.empty:
                continue
            gap = 100.0 * (both[m] - both["Exact-ILP"]) / both["Exact-ILP"]
            opt = int((both[m] == both["Exact-ILP"]).sum())
            log(f"{m:<14} vs Exact  : mean gap {gap.mean():6.2f}% | optimal on "
                f"{opt}/{len(both)} instances")

    # ------------------------------------------------ paired Wilcoxon tests --
    if _HAS_WILCOXON and "Greedy" in piv.columns:
        log("")
        log("Paired Wilcoxon signed-rank tests (H1: method < Greedy):")
        for m in methods:
            if m in ("Greedy", "LP-LB"):
                continue
            both = piv[[m, "Greedy"]].dropna()
            d = (both[m] - both["Greedy"]).values
            if np.count_nonzero(d) < 6:
                continue
            try:
                stat, p = _wilcoxon(both[m].values, both["Greedy"].values,
                                    alternative="less", zero_method="wilcox")
                star = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns"))
                log(f"  {m:<14} W={stat:10.1f}  p={p:.3e}  {star}   (n={len(both)})")
            except Exception:
                pass

    # ------------------------------------------------- plain-English verdict --
    # Printed last so the bottom of the log answers "is this paper-ready?"
    # without anyone having to open a CSV.
    banner("VERDICT")
    ok_all = True
    if "Greedy" in piv.columns:
        for m in ("GNN-RL", "GNN-RL (sampled)", "GNN-RL+ILS"):
            if m not in piv.columns:
                continue
            r = (piv[m] / piv["Greedy"]).dropna()
            if r.empty:
                continue
            verdict = "BEATS greedy" if r.mean() < 1.0 else "LOSES to greedy"
            log(f"  {m:<20} {r.mean():.4f} x greedy   -> {verdict}")
            if m == "GNN-RL (sampled)" and r.mean() >= 1.0:
                ok_all = False
        by_fam = (piv["GNN-RL"] / piv["Greedy"]).groupby(level="family").mean() \
            if "GNN-RL" in piv.columns else None
        if by_fam is not None:
            log("")
            log("  per graph family (GNN-RL / Greedy, lower is better):")
            for fam, v in by_fam.sort_values().items():
                mark = "ok  " if v < 1.0 else "WORSE"
                log(f"    {mark} {FAMILY_LABEL.get(fam, fam):<22} {v:.4f}")
                if v >= 1.0:
                    ok_all = False
    n_exact = int((df["method"] == "Exact-ILP").sum())
    log("")
    log(f"  exact-solver rows: {n_exact}" + ("" if n_exact else "   <-- MISSING, exact never ran"))
    log("")
    log("  RESULT: " + ("paper-ready - the learned policy wins on every family"
                        if ok_all and n_exact
                        else "usable, but see the WORSE/MISSING lines above"))
    return df


# =========================================================================== #
# 12.  Ablation study
# =========================================================================== #


def run_ablation(net, device, outdir: str, sizes=(1000, 5000), seeds=(0, 1)) -> None:
    if net is None:
        return
    banner("ABLATION: decoding strategy")
    rows = []
    variants = [
        ("sequential (k=1)", dict(rollouts=1, temperature=0.0, decode_batch=1, prune=True)),
        ("conflict-free (adaptive k)", dict(rollouts=1, temperature=0.0, decode_batch=0, prune=True)),
        ("no redundancy pruning", dict(rollouts=1, temperature=0.0, decode_batch=0, prune=False)),
        ("4 stochastic rollouts", dict(rollouts=4, temperature=0.15, decode_batch=0, prune=True)),
        ("8 stochastic rollouts", dict(rollouts=8, temperature=0.15, decode_batch=0, prune=True)),
    ]
    for fam in ("er", "ba", "rgg", "grid"):
        for n in sizes:
            for sd in seeds:
                g = make_graph(fam, n, seed=7000 + sd)
                gd = greedy_mtds(g, rng=np.random.default_rng(sd))
                for label, kw in variants:
                    t0 = time.time()
                    r = gnn_solve(net, g, device, rng=np.random.default_rng(sd), **kw)
                    rows.append({"family": fam, "n": g.n, "seed": sd, "variant": label,
                                 "size": r.size, "seconds": time.time() - t0,
                                 "forward_passes": r.extra.get("forward_passes"),
                                 "greedy": int(gd.size),
                                 "ratio": r.size / max(1, gd.size)})
    if _HAS_PANDAS and rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(outdir, "ablation_decoding.csv"), index=False)
        s = df.groupby("variant").agg(
            mean_ratio=("ratio", "mean"), mean_seconds=("seconds", "mean"),
            mean_forwards=("forward_passes", "mean")
        ).sort_values("mean_ratio")
        for v, r in s.iterrows():
            log(f"  {v:<28} ratio-to-greedy {r.mean_ratio:.4f} | "
                f"{r.mean_seconds:7.2f}s | {r.mean_forwards:8.1f} forward passes")


# =========================================================================== #
# 13.  Self-test suite
# =========================================================================== #


def selftest() -> bool:
    banner("SELF-TEST")
    ok = True
    rng = np.random.default_rng(0)

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        log(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
        ok = ok and cond

    # --- graph construction ------------------------------------------------ #
    g = Graph.from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 1)])
    check("CSR build / dedup", g.m == 5 and np.all(g.deg == 2))

    # --- total domination semantics --------------------------------------- #
    p4 = Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)])
    check("P4: {1,2} is total dominating", is_total_dominating(p4, [1, 2]))
    check("P4: {0,2} is NOT total dominating", not is_total_dominating(p4, [0, 2]))
    check("P4: gamma_t = 2", len(brute_force_mtds(p4)) == 2)

    star = Graph.from_edges(5, [(0, 1), (0, 2), (0, 3), (0, 4)])
    bf = brute_force_mtds(star)
    check("Star K1,4: gamma_t = 2", len(bf) == 2, f"(got {sorted(map(int,bf))})")

    # --- greedy feasibility & optimality bound ----------------------------- #
    for i in range(25):
        n = int(rng.integers(8, 40))
        gg = make_graph(["er", "ba", "ws", "rgg"][i % 4], n, seed=i)
        D = greedy_mtds(gg, rng=rng)
        if not is_total_dominating(gg, D):
            check("greedy feasibility", False, f"instance {i}")
            break
    else:
        check("greedy feasibility on 25 random graphs", True)

    # --- exact vs brute force ---------------------------------------------- #
    agree = True
    for i in range(8):
        n = int(rng.integers(8, 15))
        gg = make_graph("er", n, seed=500 + i)
        bf = brute_force_mtds(gg)
        er = exact_mtds(gg, time_limit=20.0)
        if bf is None or er.size is None or er.size != len(bf):
            agree = False
            log(f"    mismatch on instance {i}: brute={None if bf is None else len(bf)} "
                f"exact={er.size} status={er.status}", "WARN")
            break
    check("exact ILP + kernelization == brute force (8 graphs)", agree)

    # --- exact solver accepts a numpy warm start --------------------------- #
    # Regression guard: the benchmark always hands exact_mtds a numpy incumbent,
    # and `arr or []` on a multi-element array raises ValueError.  Every earlier
    # test called exact_mtds with warm_start=None, so this path was untested.
    warm_ok = True
    for i in range(4):
        gg = make_graph(["er", "ba", "ws", "rgg"][i], int(rng.integers(25, 60)), seed=900 + i)
        hint = greedy_mtds(gg, rng=rng)
        try:
            a = exact_mtds(gg, 25.0, warm_start=hint)          # numpy array
            b = exact_mtds(gg, 25.0, warm_start=list(map(int, hint)))  # python list
            c = exact_mtds(gg, 25.0, warm_start=None)
            if not (a.size == b.size == c.size) or a.size is None:
                warm_ok = False
                break
            if a.size > hint.size:  # a warm start must never hurt the optimum
                warm_ok = False
                break
        except Exception as exc:
            log(f"    warm-start raised {type(exc).__name__}: {exc}", "WARN")
            warm_ok = False
            break
    check("exact solver accepts numpy/list/None warm starts", warm_ok)

    # --- kernelization is optimality preserving ---------------------------- #
    same = True
    for i in range(6):
        gg = make_graph("ba", int(rng.integers(20, 45)), seed=800 + i)
        a = exact_mtds(gg, 25.0, use_reductions=True)
        b = exact_mtds(gg, 25.0, use_reductions=False)
        if a.size is None or b.size is None or a.size != b.size:
            same = False
            log(f"    kernel changed the optimum: {a.size} vs {b.size}", "WARN")
            break
    check("kernelization preserves the optimum", same)

    # --- LP bound is a valid lower bound ----------------------------------- #
    valid_lb = True
    for i in range(6):
        gg = make_graph("er", int(rng.integers(30, 80)), seed=300 + i)
        lb, st, _ = lp_lower_bound(gg, 30.0)
        er = exact_mtds(gg, 30.0)
        if st == "OPTIMAL" and er.size is not None and certified_lb(lb) > er.size:
            valid_lb = False
            break
    check("LP relaxation is a valid lower bound", valid_lb)

    # --- pruning keeps feasibility & never grows --------------------------- #
    gg = make_graph("rgg", 300, seed=3)
    D0 = greedy_complete(gg)
    D1 = prune_redundant(gg, D0, rng=rng)
    check("pruning: feasible and non-increasing",
          is_total_dominating(gg, D1) and D1.size <= D0.size, f"({D0.size} -> {D1.size})")

    # --- environment consistency ------------------------------------------- #
    gs = [make_graph("er", 60, seed=11), make_graph("ba", 80, seed=12)]
    gb = GraphBatch(gs, device=None, build_torch=False)
    env = BatchEnv(gb)
    env._recompute()
    for _ in range(6):
        acts = np.full(gb.B, -1, dtype=np.int64)
        valid = env.valid_mask()
        for i in range(gb.B):
            s = int(gb.starts[i]); e = s + int(gb.sizes[i])
            c = np.nonzero(valid[s:e])[0]
            if c.size:
                acts[i] = int(c[rng.integers(0, c.size)])
        env.step(acts)
    ref_ok = True
    for i in range(gb.B):
        s = int(gb.starts[i]); e = s + int(gb.sizes[i])
        sel = np.nonzero(env.selected[s:e])[0]
        cov = coverage(gs[i], sel)
        if not np.allclose(cov, env.cover[s:e]):
            ref_ok = False
    check("batched env coverage matches per-graph recomputation", ref_ok)

    # --- feature finiteness ------------------------------------------------ #
    f = env.features()
    check("features are finite and correctly shaped",
          f.shape == (gb.N, N_FEATURES) and np.all(np.isfinite(f)))

    # --- degree-percentile feature is scale-free --------------------------- #
    # On heavy-tailed graphs deg/deg_max collapses as n grows, while the rank
    # transform keeps the top-of-distribution in the same numeric range.
    ba_small = make_graph("ba", 300, seed=4)
    ba_big = make_graph("ba", 30000, seed=4)
    fs = BatchEnv(GraphBatch([ba_small], build_torch=False)).features()
    fb = BatchEnv(GraphBatch([ba_big], build_torch=False)).features()
    hub_s_maxnorm = float(np.sort(fs[:, 4])[-10:].mean())
    hub_b_maxnorm = float(np.sort(fb[:, 4])[-10:].mean())
    hub_s_rank = float(np.sort(fs[:, 12])[-10:].mean())
    hub_b_rank = float(np.sort(fb[:, 12])[-10:].mean())
    check("degree percentile is scale-free (max-norm is not)",
          abs(hub_s_rank - hub_b_rank) < 0.02 and np.all(np.isfinite(fb[:, 12])),
          f"(rank {hub_s_rank:.3f}->{hub_b_rank:.3f} vs "
          f"max-norm {hub_s_maxnorm:.3f}->{hub_b_maxnorm:.3f})")

    # --- potential-based shaping is policy-invariant ----------------------- #
    # For every trajectory the shaped return must equal -|D|/n + lambda exactly;
    # that identity is what licenses the dense reward without biasing the optimum.
    lam = 1.0
    inv_ok = True
    for trial in range(4):
        gs2 = [make_graph("er", 70, seed=200 + trial), make_graph("ba", 90, seed=300 + trial)]
        gb2 = GraphBatch(gs2, device=None, build_torch=False)
        e2 = BatchEnv(gb2, shaping=lam)
        e2._recompute()
        ret = np.zeros(gb2.B, dtype=np.float64)
        for _ in range(int(max(gb2.sizes)) + 5):
            if e2.done.all():
                break
            acts = np.full(gb2.B, -1, dtype=np.int64)
            valid = e2.valid_mask()
            for i in range(gb2.B):
                if e2.done[i]:
                    continue
                s = int(gb2.starts[i]); e = s + int(gb2.sizes[i])
                c = np.nonzero(valid[s:e])[0]
                if c.size:
                    acts[i] = int(c[rng.integers(0, c.size)])
            r, _ = e2.step(acts)
            ret += r
        for i in range(gb2.B):
            true_ret = -e2.solution(i).size / gb2.sizes[i] + lam
            if abs(true_ret - ret[i]) > 1e-6:
                inv_ok = False
    check("shaped return == -|D|/n + lambda for every trajectory", inv_ok)

    # --- conflict-free decoding never breaks feasibility ------------------- #
    if _HAS_TORCH:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net = TDSNet(N_FEATURES, 32, 2).to(dev).eval()
        gg = make_graph("er", 400, seed=77)
        r1 = gnn_solve(net, gg, dev, rollouts=1, decode_batch=1, prune=True)
        r2 = gnn_solve(net, gg, dev, rollouts=3, temperature=0.3, decode_batch=0, prune=True)
        check("untrained-net decoding is feasible (k=1)", is_total_dominating(gg, r1.solution))
        check("untrained-net decoding is feasible (conflict-free, sampled)",
              is_total_dominating(gg, r2.solution))
        check("forward pass is finite", np.isfinite(r1.size) and r1.size > 0)

    # --- ILS never worsens ------------------------------------------------- #
    gg = make_graph("ws", 400, seed=5)
    D = greedy_mtds(gg, rng=rng)
    D2 = iterated_local_search(gg, D, 1.5, rng)
    check("ILS is feasible and non-increasing",
          is_total_dominating(gg, D2) and D2.size <= D.size, f"({D.size} -> {D2.size})")

    # --- scaling smoke test ------------------------------------------------ #
    t0 = time.time()
    big = make_graph("ba", 20000, seed=1)
    Db = greedy_mtds(big, rng=rng)
    check("greedy on n=20000", is_total_dominating(big, Db),
          f"|D|={Db.size} in {time.time()-t0:.2f}s")

    log("")
    log(f"SELF-TEST {'PASSED' if ok else 'FAILED'}")
    return ok


# =========================================================================== #
# 14.  Single-graph solve (user-supplied instance)
# =========================================================================== #


def solve_single(g: Graph, net, device, bc: BenchConfig) -> Dict[str, Any]:
    banner(f"SOLVING {g.name}  (n={g.n}, m={g.m}, avg deg {2*g.m/max(1,g.n):.2f})")
    iso = g.isolated()
    if iso.size:
        log(f"{iso.size} isolated vertices -> NO total dominating set exists. "
            f"Repairing by attachment for a comparable benchmark.", "WARN")
        g = ensure_no_isolated(g, np.random.default_rng(0), "connect")
    rows = benchmark_instance(g, net, device, bc, seed=0)
    for r in rows:
        log(f"  {r['method']:<14} |D| = {str(r['size']):>8}   "
            f"{r['seconds']:8.3f}s   feasible={r['feasible']}   {r.get('status','')}")
    return {"graph": g.name, "n": g.n, "m": g.m, "rows": rows}


# =========================================================================== #
# 15.  CLI
# =========================================================================== #

PROFILES = {
    "quick": dict(
        minutes=3.0, sizes=(200, 500, 1000), seeds=(0,),
        families=("er", "ba", "rgg", "grid"), exact_max_n=120, exact_time=20.0,
        ls_seconds=1.0, lp_max_n=3000, lp_time=60.0, rollouts=2, ablation=False,
        n_max=120, val_every=10, val_graphs=6,
    ),
    "standard": dict(
        minutes=30.0, sizes=(200, 500, 1000, 2000, 5000, 10000), seeds=(0, 1, 2),
        families=("er", "ba", "ws", "rgg", "plc", "grid", "tri", "hex"),
        exact_max_n=200, exact_time=60.0, ls_seconds=5.0, lp_max_n=20000,
        lp_time=300.0, rollouts=4, ablation=True, n_max=220, val_every=25,
        val_graphs=12,
    ),
    # ----------------------------------------------------------------------- #
    # THE ONE TO USE FOR A PAPER.  Tuned from a measured 13-hour run so that it
    # completes inside Kaggle's 12-hour cap with margin:
    #   * training stops at 150 min - the validation curve plateaus near round
    #     3000 (~1.6 h), so a longer budget buys nothing;
    #   * ls_seconds=5 not 20 - local search runs TWICE per instance, so 20 s
    #     silently cost 40 s on every one of 320 instances (~2.7 h total);
    #   * lp_time=600 - n=50,000 LP bounds need ~400 s and were timing out.
    # Expected wall clock: ~5.5 h on 2x T4.
    # ----------------------------------------------------------------------- #
    "paper": dict(
        minutes=150.0, sizes=(200, 500, 1000, 2000, 5000, 10000, 20000, 50000),
        seeds=(0, 1, 2),
        families=("er", "ba", "ws", "rgg", "plc", "grid", "tri", "hex"),
        exact_max_n=400, exact_time=120.0, ls_seconds=5.0, lp_max_n=50000,
        lp_time=600.0, rollouts=8, ablation=True, n_max=320, val_every=25,
        val_graphs=16,
    ),
    "full": dict(
        minutes=180.0, sizes=(200, 500, 1000, 2000, 5000, 10000, 20000, 50000),
        seeds=(0, 1, 2, 3, 4),
        families=("er", "ba", "ws", "rgg", "plc", "grid", "tri", "hex"),
        exact_max_n=400, exact_time=180.0, ls_seconds=20.0, lp_max_n=50000,
        lp_time=600.0, rollouts=8, ablation=True, n_max=320, val_every=25,
        val_graphs=16,
    ),
}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Minimum Total Dominating Set: Exact vs. Greedy vs. GNN+RL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", choices=list(PROFILES), default="paper")
    p.add_argument("--outdir", default="mtds_out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selftest", action="store_true", help="run the test-suite and exit")

    p.add_argument("--train-minutes", type=float, default=None)
    p.add_argument("--no-train", action="store_true")
    p.add_argument("--load", default=None, help="path to a checkpoint")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-graphs", type=int, default=24)
    p.add_argument("--learn-batch", type=int, default=48)
    p.add_argument("--nstep", type=int, default=3)
    p.add_argument("--shaping", type=float, default=1.0,
                   help="potential-based shaping weight; 0 disables it (reward ablation)")
    p.add_argument("--updates-per-round", type=int, default=48)
    p.add_argument("--multi-gpu", choices=["auto", "actor_learner", "data_parallel", "off"],
                   default="auto")

    p.add_argument("--families", default=None, help="comma-separated benchmark families")
    p.add_argument("--sizes", default=None, help="comma-separated instance sizes")
    p.add_argument("--seeds", type=int, default=None, help="instances per (family, size)")
    p.add_argument("--max-n", type=int, default=None, help="drop benchmark sizes above this")
    p.add_argument("--exact-max-n", type=int, default=None)
    p.add_argument("--exact-time", type=float, default=None)
    p.add_argument("--lp-max-n", type=int, default=None)
    p.add_argument("--lp-time", type=float, default=None,
                   help="seconds per LP lower bound; n=50k needs ~600s")
    p.add_argument("--ls-seconds", type=float, default=None)
    p.add_argument("--rollouts", type=int, default=None)
    p.add_argument("--decode-batch", type=int, default=0,
                   help="conflict-free commits per forward pass (0 = adaptive, 1 = sequential)")
    p.add_argument("--no-exact", action="store_true")
    p.add_argument("--no-lp", action="store_true")
    p.add_argument("--no-ls", action="store_true")
    p.add_argument("--no-ablation", action="store_true")
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--graph-file", default=None, help="solve one edge-list/DIMACS file")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    global _LOG_FILE
    args = build_argparser().parse_args(argv)

    if args.selftest:
        set_global_seed(args.seed)
        return 0 if selftest() else 1

    os.makedirs(args.outdir, exist_ok=True)
    _LOG_FILE = open(os.path.join(args.outdir, "run.log"), "a")
    set_global_seed(args.seed)
    prof = PROFILES[args.profile]

    banner("MTDS-Solve : Minimum Total Dominating Set")
    log(f"python {platform.python_version()} | numpy {np.__version__} | "
        f"scipy {sp.__version__ if hasattr(sp,'__version__') else '?'} | "
        f"torch {torch.__version__ if _HAS_TORCH else 'MISSING'}")
    log(f"solvers: CP-SAT={_HAS_ORTOOLS}  HiGHS-MILP={_HAS_HIGHS_MILP}  CBC={_HAS_PULP} "
        f"| networkx={_HAS_NX} | pandas={_HAS_PANDAS}")
    dm = DeviceManager(args.multi_gpu)
    log(dm.describe())
    log(f"profile={args.profile}  outdir={os.path.abspath(args.outdir)}")

    # ------------------------------------------------------------ training --
    net, history, dev = None, None, None
    if _HAS_TORCH:
        if args.load:
            dev = dm.actor
            net, ck = load_model(args.load, dev)
            history = ck.get("history")
            log(f"loaded checkpoint {args.load} (best val ratio "
                f"{ck.get('best_val', float('nan')):.4f})")
        elif not args.no_train:
            tcfg = TrainConfig(
                hidden=args.hidden, layers=args.layers, lr=args.lr,
                batch_graphs=args.batch_graphs, learn_batch=args.learn_batch,
                nstep=args.nstep, shaping=args.shaping,
                updates_per_round=args.updates_per_round,
                minutes=args.train_minutes if args.train_minutes is not None else prof["minutes"],
                n_max=prof["n_max"], val_every=prof["val_every"],
                val_graphs=prof["val_graphs"], seed=args.seed, multi_gpu=dm.mode,
            )
            tr = Trainer(tcfg, dm, args.outdir)
            tr.train()
            tr.save(os.path.join(args.outdir, "mtds_gnn.pt"))
            history = tr.history
            # Hand out the actor replica together with the device it lives on.
            net, dev = tr.actor, tr.infer_device
        else:
            log("training skipped and no checkpoint given: the learned solver is disabled", "WARN")
    else:
        log("PyTorch not available: running exact + greedy only", "WARN")

    # -------------------------------------------------- benchmark settings --
    fams = tuple(args.families.split(",")) if args.families else tuple(prof["families"])
    sizes = tuple(int(s) for s in args.sizes.split(",")) if args.sizes else tuple(prof["sizes"])
    if args.max_n:
        sizes = tuple(s for s in sizes if s <= args.max_n)
    nseeds = args.seeds if args.seeds is not None else len(prof["seeds"])
    bc = BenchConfig(
        families=fams, sizes=sizes, seeds=tuple(range(nseeds)),
        exact_max_n=args.exact_max_n if args.exact_max_n is not None else prof["exact_max_n"],
        exact_time=args.exact_time if args.exact_time is not None else prof["exact_time"],
        lp_max_n=args.lp_max_n if args.lp_max_n is not None else prof["lp_max_n"],
        lp_time=args.lp_time if args.lp_time is not None else prof["lp_time"],
        ls_seconds=args.ls_seconds if args.ls_seconds is not None else prof["ls_seconds"],
        gnn_rollouts=args.rollouts if args.rollouts is not None else prof["rollouts"],
        decode_batch=args.decode_batch,
        run_ls=not args.no_ls, run_exact=not args.no_exact, run_lp=not args.no_lp,
    )

    # ------------------------------------------------- user-supplied graph --
    if args.graph_file:
        g = load_graph_file(args.graph_file)
        out = solve_single(g, net, dev, bc)
        with open(os.path.join(args.outdir, "single_graph_result.json"), "w") as fh:
            json.dump(out, fh, indent=2, default=str)
        make_tables(out["rows"], args.outdir)
        return 0

    rows: List[Dict[str, Any]] = []
    if not args.no_bench:
        rows = run_benchmark(net, dev, bc, args.outdir)
        make_tables(rows, args.outdir)
        make_figures(rows, history, args.outdir)

    if prof["ablation"] and not args.no_ablation and net is not None:
        abl_sizes = tuple(s for s in (1000, 5000) if s <= max(sizes or (1000,)))
        run_ablation(net, dev, args.outdir, sizes=abl_sizes or (1000,))

    meta = {
        "profile": args.profile,
        "devices": dm.describe(),
        "bench": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(bc).items()},
        "solvers": {"cpsat": _HAS_ORTOOLS, "highs": _HAS_HIGHS_MILP, "cbc": _HAS_PULP},
        "elapsed_seconds": time.time() - _T0,
    }
    with open(os.path.join(args.outdir, "run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    banner("DONE")
    log(f"artifacts in {os.path.abspath(args.outdir)}:")
    for f in sorted(os.listdir(args.outdir)):
        log(f"  {f}")
    if _LOG_FILE:
        _LOG_FILE.close()
        _LOG_FILE = None
    return 0


if __name__ == "__main__":
    sys.exit(main())
