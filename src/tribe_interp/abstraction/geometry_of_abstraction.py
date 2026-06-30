"""Geometry of abstraction: CCGP and shattering dimensionality.

Implements the two complementary descriptors introduced by Bernardi et al.
(2020, *Cell*, "The geometry of abstraction in the hippocampus and prefrontal
cortex"):

* **Shattering dimensionality (SD)** -- the average cross-validated decoding
  accuracy over *all* balanced dichotomies of the conditions. High SD means
  many arbitrary partitions are linearly separable, i.e. the representation is
  high-dimensional / expressive (the signature of non-linear mixed selectivity,
  Rigotti et al. 2013).

* **Cross-condition generalisation performance (CCGP)** -- for a *meaningful*
  dichotomy, the accuracy of a linear decoder trained on a subset of conditions
  and tested on held-out conditions that differ along the *other* variables.
  High CCGP means the dichotomy is encoded in an abstract / factorised format
  that generalises, i.e. low-dimensional and disentangled.

The scientific interest (see docs) is that SD and CCGP have *identical*
operational definitions for model units and for neural populations, so a map
produced from TRIBE is directly testable against electrophysiology.

Conventions
-----------
``X``      : (n_trials, n_features) activations.
``conditions`` : (n_trials,) integer condition id in ``[0, C)``.
A *dichotomy* is a length-``C`` boolean array assigning each condition to one
of two classes (balanced => equal numbers per class).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ArrayLike = np.ndarray


def _make_classifier(kind: str, C: float):
    """Linear decoder with per-feature standardisation.

    Standardisation matters for high-dimensional neural/model activations: the
    L2 penalty of logistic/SVC is scale-sensitive, so features with larger
    variance would otherwise dominate the decision boundary and inflate
    cross-condition performance artefactually. The scaler is fit on the training
    fold only (inside the pipeline), preventing leakage from test conditions.
    """
    if kind == "logistic":
        clf = LogisticRegression(C=C, max_iter=2000)
    elif kind == "svm":
        clf = LinearSVC(C=C, dual="auto", max_iter=5000)
    else:
        raise ValueError(f"unknown classifier: {kind}")
    return make_pipeline(StandardScaler(), clf)


def enumerate_balanced_dichotomies(n_conditions: int) -> list[np.ndarray]:
    """All balanced dichotomies of ``n_conditions`` conditions (up to complement).

    For ``C`` conditions there are ``(C choose C/2) / 2`` balanced dichotomies.
    ``C`` must be even.
    """
    if n_conditions % 2 != 0:
        raise ValueError("number of conditions must be even for balanced dichotomies")
    half = n_conditions // 2
    conds = list(range(n_conditions))
    seen = set()
    dichotomies = []
    for combo in itertools.combinations(conds, half):
        key = frozenset(combo)
        comp = frozenset(conds) - key
        if comp in seen:
            continue
        seen.add(key)
        mask = np.zeros(n_conditions, dtype=bool)
        mask[list(combo)] = True
        dichotomies.append(mask)
    return dichotomies


def _decode_dichotomy(
    X: ArrayLike,
    conditions: ArrayLike,
    dichotomy: ArrayLike,
    n_splits: int,
    classifier: str,
    C: float,
    rng: np.random.Generator,
) -> float:
    """Cross-validated balanced accuracy for one dichotomy (trial-level CV)."""
    labels = dichotomy[conditions].astype(int)
    n = X.shape[0]
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_splits)
    accs = []
    for i in range(n_splits):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(n_splits) if j != i])
        if len(np.unique(labels[train_idx])) < 2 or len(np.unique(labels[test_idx])) < 2:
            continue
        clf = _make_classifier(classifier, C)
        clf.fit(X[train_idx], labels[train_idx])
        pred = clf.predict(X[test_idx])
        # balanced accuracy
        acc = _balanced_accuracy(labels[test_idx], pred)
        accs.append(acc)
    return float(np.mean(accs)) if accs else float("nan")


def _balanced_accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    classes = np.unique(y_true)
    recalls = []
    for c in classes:
        m = y_true == c
        if m.sum() == 0:
            continue
        recalls.append(np.mean(y_pred[m] == c))
    return float(np.mean(recalls))


def shattering_dimensionality(
    X: ArrayLike,
    conditions: ArrayLike,
    n_splits: int = 4,
    classifier: str = "logistic",
    C: float = 1.0,
    max_dichotomies: int | None = None,
    seed: int | np.random.Generator | None = 0,
) -> dict:
    """Average decoding accuracy over balanced dichotomies.

    Returns a dict with ``mean`` (the SD score), ``per_dichotomy`` accuracies,
    and ``fraction_separable`` (fraction with accuracy > 0.5 + small margin).
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    conditions = np.asarray(conditions)
    C_cond = int(conditions.max()) + 1
    dichotomies = enumerate_balanced_dichotomies(C_cond)
    if max_dichotomies is not None and len(dichotomies) > max_dichotomies:
        sel = rng.choice(len(dichotomies), size=max_dichotomies, replace=False)
        dichotomies = [dichotomies[i] for i in sel]
    accs = np.array(
        [
            _decode_dichotomy(X, conditions, d, n_splits, classifier, C, rng)
            for d in dichotomies
        ]
    )
    accs = accs[~np.isnan(accs)]
    return {
        "mean": float(np.mean(accs)) if accs.size else float("nan"),
        "per_dichotomy": accs,
        "fraction_separable": float(np.mean(accs > 0.55)) if accs.size else float("nan"),
        "n_dichotomies": int(accs.size),
    }


def ccgp(
    X: ArrayLike,
    conditions: ArrayLike,
    dichotomy: ArrayLike,
    classifier: str = "logistic",
    C: float = 1.0,
    seed: int | np.random.Generator | None = 0,
) -> dict:
    """Cross-condition generalisation performance for one dichotomy.

    For every pair ``(a in classA, b in classB)`` the decoder is trained on the
    remaining conditions ``(classA \\ {a})`` vs ``(classB \\ {b})`` and tested on
    the held-out conditions ``{a, b}``. Averaging over all such held-out pairs
    measures whether the dichotomy is linearly readable in a way that
    *generalises across the untrained conditions* -- the hallmark of an abstract
    (factorised) code.
    """
    X = np.asarray(X, dtype=float)
    conditions = np.asarray(conditions)
    classA = np.where(dichotomy)[0]
    classB = np.where(~dichotomy)[0]
    if len(classA) < 2 or len(classB) < 2:
        raise ValueError("CCGP requires >=2 conditions per side for held-out generalisation")

    accs = []
    for a in classA:
        for b in classB:
            train_conds_A = [c for c in classA if c != a]
            train_conds_B = [c for c in classB if c != b]
            train_mask = np.isin(conditions, train_conds_A + train_conds_B)
            test_mask = np.isin(conditions, [a, b])
            y_train = np.isin(conditions[train_mask], classA).astype(int)
            y_test = np.isin(conditions[test_mask], classA).astype(int)
            clf = _make_classifier(classifier, C)
            clf.fit(X[train_mask], y_train)
            pred = clf.predict(X[test_mask])
            accs.append(_balanced_accuracy(y_test, pred))
    accs = np.array(accs)
    return {
        "mean": float(np.mean(accs)),
        "per_split": accs,
        "n_splits": int(accs.size),
    }


def _shuffle_null_ccgp(
    X: ArrayLike,
    conditions: ArrayLike,
    dichotomy: ArrayLike,
    n_perm: int,
    classifier: str,
    C: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Null CCGP by shuffling the condition->class assignment of the dichotomy."""
    C_cond = int(conditions.max()) + 1
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(C_cond)
        shuffled = dichotomy[perm]
        # keep balanced; permuting a balanced mask stays balanced
        try:
            null[i] = ccgp(X, conditions, shuffled, classifier, C, seed=rng)["mean"]
        except ValueError:
            null[i] = np.nan
    return null[~np.isnan(null)]


@dataclass
class AbstractionResult:
    ccgp: float
    ccgp_p: float
    shattering: float
    shattering_p: float
    fraction_separable: float


def abstraction_geometry(
    X: ArrayLike,
    conditions: ArrayLike,
    target_dichotomy: ArrayLike,
    n_perm: int = 200,
    classifier: str = "logistic",
    C: float = 1.0,
    max_dichotomies: int | None = 200,
    seed: int | np.random.Generator | None = 0,
) -> AbstractionResult:
    """Full abstraction-geometry summary for one representation.

    Computes CCGP for ``target_dichotomy`` and shattering dimensionality over
    all (or ``max_dichotomies`` sampled) balanced dichotomies, each with a
    permutation-based p-value against a label-shuffled null.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    cc = ccgp(X, conditions, target_dichotomy, classifier, C, seed=rng)
    sd = shattering_dimensionality(
        X, conditions, classifier=classifier, C=C, max_dichotomies=max_dichotomies, seed=rng
    )

    cc_null = _shuffle_null_ccgp(X, conditions, target_dichotomy, n_perm, classifier, C, rng)
    cc_p = float((np.sum(cc_null >= cc["mean"]) + 1) / (cc_null.size + 1)) if cc_null.size else float("nan")

    # SD null: chance is 0.5; use a binomial-style permutation by shuffling all labels
    sd_null = np.empty(n_perm)
    for i in range(n_perm):
        perm_conditions = conditions.copy()
        rng.shuffle(perm_conditions)
        sd_null[i] = shattering_dimensionality(
            X, perm_conditions, classifier=classifier, C=C,
            max_dichotomies=min(20, max_dichotomies or 20), seed=rng,
        )["mean"]
    sd_p = float((np.sum(sd_null >= sd["mean"]) + 1) / (sd_null.size + 1))

    return AbstractionResult(
        ccgp=cc["mean"],
        ccgp_p=cc_p,
        shattering=sd["mean"],
        shattering_p=sd_p,
        fraction_separable=sd["fraction_separable"],
    )
