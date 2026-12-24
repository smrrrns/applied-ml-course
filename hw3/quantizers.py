"""Small-budget quantizers with a common reconstruction interface."""

from itertools import product

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances


def distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return squared distances without allocating a 3D difference array."""
    return euclidean_distances(x, centers, squared=True)


def decode(books: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Sum selected words. Inactive coordinates are stored as zeros."""
    return books[np.arange(len(books)), codes].sum(axis=1)


def exhaustive(x: np.ndarray, books: np.ndarray) -> np.ndarray:
    """Search all combinations at small bit budgets."""
    m, k, _ = books.shape
    combinations = np.array(list(product(range(k), repeat=m)))
    candidates = decode(books, combinations)
    return combinations[distances(x, candidates).argmin(axis=1)]


def chain_codes(x: np.ndarray, books: np.ndarray) -> np.ndarray:
    """Minimize the sum of edge costs by dynamic programming."""
    m, k, d = books.shape
    cost = np.zeros((len(x), k))
    parents = []

    for i, dims in enumerate(np.array_split(np.arange(d), m - 1)):
        left, right = books[i:i + 2, :, dims]
        pairs = left[:, None, :] + right[None, :, :]
        edge = distances(x[:, dims], pairs.reshape(k * k, -1))

        # Keep the cheapest prefix for each possible right endpoint.
        total = cost[:, :, None] + edge.reshape(len(x), k, k)
        parents.append(total.argmin(axis=1))
        cost = total.min(axis=1)

    codes = np.empty((len(x), m), dtype=int)
    codes[:, -1] = cost.argmin(axis=1)
    for i in reversed(range(m - 1)):
        codes[:, i] = parents[i][np.arange(len(x)), codes[:, i + 1]]
    return codes


def encode(x: np.ndarray, books: np.ndarray, method: str) -> np.ndarray:
    """Select the minimum-error code for each vector."""
    if method == "AQ":
        return exhaustive(x, books)
    if method == "TQ":
        return chain_codes(x, books)

    if method != "PQ":
        raise ValueError(method)

    blocks = np.array_split(np.arange(x.shape[1]), len(books))
    return np.column_stack([
        distances(x[:, dims], book[:, dims]).argmin(axis=1)
        for dims, book in zip(blocks, books, strict=True)
    ])


def fit(
    x: np.ndarray, method: str, m: int, k: int, seed: int, steps: int
) -> np.ndarray:
    """Initialize dictionaries and alternate coding with least squares."""
    d = x.shape[1]
    books = np.zeros((m, k, d))
    edges = np.array_split(np.arange(d), m - 1)

    if method == "TQ":
        supports = [
            np.concatenate(edges[max(i - 1, 0):i + 1]) for i in range(m)
        ]
    elif method == "AQ":
        supports = [np.arange(d)] * m
    else:
        supports = np.array_split(np.arange(d), m)

    residual = x.copy()
    for i, dims in enumerate(supports):
        model = KMeans(n_clusters=k, n_init=5, random_state=seed + i)
        ids = model.fit_predict(residual[:, dims])
        books[i][:, dims] = model.cluster_centers_
        residual[:, dims] -= model.cluster_centers_[ids]

    if method == "PQ":
        return books

    # Each coordinate group has its own set of active dictionaries.
    groups = [(range(m), np.arange(d))] if method == "AQ" else [
        ((i, i + 1), dims) for i, dims in enumerate(edges)
    ]
    codes = encode(x, books, method)
    for _ in range(steps):
        for active, dims in groups:
            design = np.eye(k)[codes[:, active]].reshape(len(x), -1)
            solution = np.linalg.lstsq(design, x[:, dims], rcond=None)[0]
            for i, block in zip(active, np.split(solution, len(active))):
                books[i][:, dims] = block

        updated = encode(x, books, method)
        if np.array_equal(updated, codes):
            break
        codes = updated
    return books
