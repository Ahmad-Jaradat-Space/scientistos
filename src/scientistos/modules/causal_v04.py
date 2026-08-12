from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize

from .causal import CausalEstimate


@dataclass(frozen=True)
class CausalGraph:
    edges: tuple[tuple[str, str], ...]

    @property
    def nodes(self) -> set[str]:
        return {x for e in self.edges for x in e}

    def parents(self, node: str) -> set[str]:
        return {a for a, b in self.edges if b == node}

    def children(self, node: str) -> set[str]:
        return {b for a, b in self.edges if a == node}

    def ancestors(self, nodes: Iterable[str]) -> set[str]:
        found, stack = set(nodes), list(nodes)
        while stack:
            cur = stack.pop()
            for p in self.parents(cur):
                if p not in found:
                    found.add(p)
                    stack.append(p)
        return found

    def descendants(self, node: str) -> set[str]:
        found, stack = set(), list(self.children(node))
        while stack:
            cur = stack.pop()
            if cur in found:
                continue
            found.add(cur)
            stack.extend(self.children(cur) - found)
        return found

    def _trails(self, start: str, end: str) -> list[list[str]]:
        undirected: dict[str, set[str]] = {n: set() for n in self.nodes | {start, end}}
        for a, b in self.edges:
            undirected[a].add(b)
            undirected[b].add(a)
        trails: list[list[str]] = []

        def dfs(cur: str, path: list[str]) -> None:
            if cur == end:
                trails.append(path.copy())
                return
            for nxt in undirected[cur]:
                if nxt not in path:
                    dfs(nxt, [*path, nxt])

        dfs(start, [start])
        return trails

    def d_separated(self, x: str, y: str, conditioned: Iterable[str] = ()) -> bool:
        z = set(conditioned)
        anc_z = self.ancestors(z)
        for path in self._trails(x, y):
            active = True
            for i in range(1, len(path) - 1):
                prev, mid, nxt = path[i - 1 : i + 2]
                collider = (prev, mid) in self.edges and (nxt, mid) in self.edges
                if collider:
                    if mid not in z and mid not in anc_z:
                        active = False
                        break
                elif mid in z:
                    active = False
                    break
            if active:
                return False
        return True

    def backdoor_adjustment_sets(
        self, treatment: str, outcome: str, *, max_size: int = 5
    ) -> tuple[tuple[str, ...], ...]:
        candidates = sorted(self.nodes - {treatment, outcome} - self.descendants(treatment))
        # Remove arrows emitted by treatment, then require d-separation between treatment and outcome.
        mutilated = CausalGraph(tuple((a, b) for a, b in self.edges if a != treatment))
        valid: list[tuple[str, ...]] = []
        for size in range(min(max_size, len(candidates)) + 1):
            for subset in itertools.combinations(candidates, size):
                # retain minimal sets only
                if mutilated.d_separated(treatment, outcome, subset) and not any(
                    set(v).issubset(subset) for v in valid
                ):
                    valid.append(subset)
        return tuple(valid)

    def satisfies_frontdoor(self, treatment: str, mediator: str, outcome: str) -> bool:
        # Pearl front-door conditions via d-separation checks on mutilated graphs.
        if (treatment, mediator) not in self.edges:
            return False

        # M intercepts all directed paths X -> Y: remove M and see if directed path remains.
        def directed_path(start: str, end: str, forbidden: str | None = None) -> bool:
            stack = [start]
            seen = set()
            while stack:
                cur = stack.pop()
                if cur == end:
                    return True
                if cur in seen:
                    continue
                seen.add(cur)
                for ch in self.children(cur):
                    if ch != forbidden:
                        stack.append(ch)
            return False

        if directed_path(treatment, outcome, forbidden=mediator):
            return False
        # no unblocked backdoor X -> M
        no_xm_backdoor = CausalGraph(
            tuple((a, b) for a, b in self.edges if a != treatment)
        ).d_separated(treatment, mediator, ())
        # all M -> Y backdoors blocked by X
        no_my_backdoor = CausalGraph(
            tuple((a, b) for a, b in self.edges if a != mediator)
        ).d_separated(mediator, outcome, (treatment,))
        return no_xm_backdoor and no_my_backdoor


def propensity_scores(
    treatment: Iterable[int], covariates: Iterable[Iterable[float]]
) -> np.ndarray:
    t = np.asarray(list(treatment), float)
    x = np.asarray(list(covariates), float)
    if x.ndim == 1:
        x = x[:, None]
    X = sm.add_constant(x, has_constant="add")
    p = sm.GLM(t, X, family=sm.families.Binomial()).fit(disp=0).predict(X)
    return np.clip(np.asarray(p, float), 0.01, 0.99)


def ipw_ate(
    outcome: Iterable[float],
    treatment: Iterable[int],
    covariates: Iterable[Iterable[float]],
    *,
    stabilized: bool = True,
) -> CausalEstimate:
    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), float)
    p = propensity_scores(t, covariates)
    pt = float(t.mean())
    w1 = (pt if stabilized else 1.0) / p
    w0 = ((1 - pt) if stabilized else 1.0) / (1 - p)
    mu1 = float(np.sum(t * w1 * y) / np.sum(t * w1))
    mu0 = float(np.sum((1 - t) * w0 * y) / np.sum((1 - t) * w0))
    influence = t * w1 * (y - mu1) - (1 - t) * w0 * (y - mu0)
    se = float(np.std(influence, ddof=1) / np.sqrt(len(y)))
    return CausalEstimate(
        "ATE via inverse probability weighting",
        mu1 - mu0,
        se,
        (
            "consistency",
            "exchangeability conditional on covariates",
            "positivity",
            "correct propensity model",
        ),
        {
            "min_propensity": float(p.min()),
            "max_propensity": float(p.max()),
            "effective_n": float(
                (np.sum(np.where(t > 0.5, w1, w0)) ** 2) / np.sum(np.where(t > 0.5, w1, w0) ** 2)
            ),
        },
    )


def propensity_nearest_neighbor_ate(
    outcome: Iterable[float],
    treatment: Iterable[int],
    covariates: Iterable[Iterable[float]],
    *,
    caliper: float = 0.2,
) -> CausalEstimate:
    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), int)
    p = propensity_scores(t, covariates)
    ti = np.where(t == 1)[0]
    ci = np.where(t == 0)[0]
    diffs = []
    for i in ti:
        j = ci[np.argmin(np.abs(p[ci] - p[i]))]
        if abs(p[j] - p[i]) <= caliper:
            diffs.append(float(y[i] - y[j]))
    if len(diffs) < 2:
        raise ValueError("insufficient matches within caliper")
    arr = np.asarray(diffs)
    return CausalEstimate(
        "ATT via nearest-neighbor propensity matching",
        float(arr.mean()),
        float(arr.std(ddof=1) / np.sqrt(len(arr))),
        ("conditional exchangeability", "positivity", "matching specification"),
        {
            "matched_treated": float(len(arr)),
            "treated_total": float(len(ti)),
            "match_rate": float(len(arr) / max(1, len(ti))),
        },
    )


def crossfit_dml_ate(
    outcome: Iterable[float],
    treatment: Iterable[int],
    covariates: Iterable[Iterable[float]],
    *,
    folds: int = 2,
    seed: int = 0,
) -> CausalEstimate:
    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), float)
    x = np.asarray(list(covariates), float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(y)
    if not (n == len(t) == x.shape[0]) or n < 20:
        raise ValueError("matching n>=20 required")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    splits = np.array_split(order, folds)
    p = np.zeros(n)
    m1 = np.zeros(n)
    m0 = np.zeros(n)
    for test in splits:
        train = np.setdiff1d(np.arange(n), test)
        Xtr = sm.add_constant(x[train], has_constant="add")
        Xte = sm.add_constant(x[test], has_constant="add")
        prop = sm.GLM(t[train], Xtr, family=sm.families.Binomial()).fit(disp=0)
        p[test] = np.clip(prop.predict(Xte), 0.02, 0.98)
        for arm, target in ((1, m1), (0, m0)):
            idx = train[t[train] == arm]
            fit = sm.OLS(y[idx], sm.add_constant(x[idx], has_constant="add")).fit()
            target[test] = fit.predict(Xte)
    psi = (m1 - m0) + t * (y - m1) / p - (1 - t) * (y - m0) / (1 - p)
    return CausalEstimate(
        "cross-fitted doubly robust ATE",
        float(psi.mean()),
        float(psi.std(ddof=1) / np.sqrt(n)),
        (
            "conditional exchangeability",
            "positivity",
            "cross-fitting",
            "one nuisance model consistently estimated",
        ),
        {"folds": float(folds), "min_propensity": float(p.min()), "max_propensity": float(p.max())},
    )


def tmle_binary_ate(
    outcome: Iterable[int], treatment: Iterable[int], covariates: Iterable[Iterable[float]]
) -> CausalEstimate:
    """One-step logistic TMLE for binary outcome/treatment with parametric nuisance models."""
    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), float)
    x = np.asarray(list(covariates), float)
    if x.ndim == 1:
        x = x[:, None]
    X = sm.add_constant(np.column_stack([t, x]), has_constant="add")
    qfit = sm.GLM(y, X, family=sm.families.Binomial()).fit(disp=0)
    X1 = sm.add_constant(np.column_stack([np.ones(len(y)), x]), has_constant="add")
    X0 = sm.add_constant(np.column_stack([np.zeros(len(y)), x]), has_constant="add")
    qobs = np.clip(qfit.predict(X), 1e-6, 1 - 1e-6)
    q1 = np.clip(qfit.predict(X1), 1e-6, 1 - 1e-6)
    q0 = np.clip(qfit.predict(X0), 1e-6, 1 - 1e-6)
    g = propensity_scores(t, x)
    H = t / g - (1 - t) / (1 - g)
    offset = np.log(qobs / (1 - qobs))
    eps = float(
        sm.GLM(y, H[:, None], family=sm.families.Binomial(), offset=offset).fit(disp=0).params[0]
    )

    def update(q: np.ndarray, h: np.ndarray) -> np.ndarray:
        logit = np.log(q / (1 - q)) + eps * h
        return 1 / (1 + np.exp(-logit))

    q1s = update(q1, 1 / g)
    q0s = update(q0, -1 / (1 - g))
    ate = float(np.mean(q1s - q0s))
    influence = H * (y - update(qobs, H)) + (q1s - q0s) - ate
    return CausalEstimate(
        "TMLE ATE for binary outcome",
        ate,
        float(np.std(influence, ddof=1) / np.sqrt(len(y))),
        (
            "consistency",
            "conditional exchangeability",
            "positivity",
            "nuisance estimation adequacy",
        ),
        {"epsilon": eps, "min_propensity": float(g.min()), "max_propensity": float(g.max())},
    )


def synthetic_control(
    pre_treated: Sequence[float],
    pre_controls: Sequence[Sequence[float]],
    post_treated: Sequence[float],
    post_controls: Sequence[Sequence[float]],
) -> CausalEstimate:
    yt = np.asarray(pre_treated, float)
    xc = np.asarray(pre_controls, float)
    yp = np.asarray(post_treated, float)
    xcp = np.asarray(post_controls, float)
    if (
        xc.ndim != 2
        or xcp.ndim != 2
        or xc.shape[0] != len(yt)
        or xcp.shape[0] != len(yp)
        or xc.shape[1] != xcp.shape[1]
    ):
        raise ValueError("control matrices must be time x controls with aligned columns")
    k = xc.shape[1]

    def obj(w):
        return float(np.mean((yt - xc @ w) ** 2))

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    res = minimize(obj, np.repeat(1 / k, k), bounds=[(0, 1)] * k, constraints=cons, method="SLSQP")
    if not res.success:
        raise RuntimeError("synthetic control optimization failed")
    counter = xcp @ res.x
    effects = yp - counter
    return CausalEstimate(
        "post-treatment ATT via synthetic control",
        float(np.mean(effects)),
        float(np.std(effects, ddof=1) / np.sqrt(max(1, len(effects))))
        if len(effects) > 1
        else None,
        ("convex-hull comparability", "no anticipation", "stable donor relationships"),
        {
            "pre_rmse": float(np.sqrt(obj(res.x))),
            "max_weight": float(np.max(res.x)),
            "n_controls": float(k),
        },
    )
