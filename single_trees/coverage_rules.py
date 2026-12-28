"""Original CART split and coverage baselines."""

import numpy as np


def _matrix(tree, X):
    """Check the source schema before passing any rows to the tree."""
    if not hasattr(tree, "tree_"):
        raise ValueError("Expected a fitted decision tree")
    names = getattr(tree, "feature_names_in_", None)
    columns = getattr(X, "columns", None)
    if columns is not None and not columns.is_unique:
        raise ValueError("Duplicate feature names")
    if names is not None and (columns is None or list(columns) != list(names)):
        raise ValueError("Expected the fitted feature names in their original order")
    if np.ma.isMaskedArray(X) and np.ma.is_masked(X):
        raise ValueError("Missing feature values")
    x = np.asarray(X)
    if x.ndim != 2 or x.shape[1] != tree.n_features_in_ or not len(x):
        raise ValueError(
            f"Expected a nonempty matrix with {tree.n_features_in_} columns"
        )
    if columns is not None:
        if any(dtype.kind not in "iuf" for dtype in X.dtypes):
            raise ValueError("Expected real numeric features")
        if x.dtype.kind == "O":  # pandas nullable numeric columns
            x = X.to_numpy(dtype=float, na_value=np.nan)
    if x.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric features")
    # The tree traverses float32 values, but split proximity uses source precision.
    with np.errstate(over="ignore"):
        if not np.isfinite(x.astype(np.float32, copy=False)).all():
            raise ValueError("Features must be finite at float32 precision")
    return x


def structural(tree, X):
    x = _matrix(tree, X)
    a = tree.decision_path(X).tocsr()
    t = tree.tree_
    ii = np.repeat(np.arange(len(X)), np.diff(a.indptr))
    j = a.indices
    internal = t.children_left[j] >= 0
    ii, j = ii[internal], j[internal]
    s = t.threshold[j]
    close = abs(x[ii, t.feature[j]] - s) <= np.spacing(np.abs(s).astype("f")).astype(
        float
    )
    return np.bincount(ii[close], minlength=len(X)) > 0, a


def coverage(path, leaves):
    n = len(leaves)
    rank = np.random.default_rng(2027).permutation(n)
    distinct = np.unique(leaves[rank], return_index=True)[1]
    leaf = rank[np.r_[np.sort(distinct), np.setdiff1d(np.arange(n), distinct)][:40]]
    # Each nonroot node encodes one incoming branch. Update the uncovered
    # branch counts only for rows that use each newly covered branch.
    a = path.tocsc()
    counts = np.diff(path.indptr).astype(int) - 1
    covered = np.zeros(path.shape[1], bool)
    covered[0] = True
    selected = []
    for _ in range(40):
        ties = np.flatnonzero(counts == counts.max())
        i = ties[np.argmin(rank[ties])]
        selected.append(i)
        for j in path.indices[path.indptr[i] : path.indptr[i + 1]]:
            if not covered[j]:
                counts[a.indices[a.indptr[j] : a.indptr[j + 1]]] -= 1
                covered[j] = True
        counts[i] = -1
    return leaf, np.array(selected)
