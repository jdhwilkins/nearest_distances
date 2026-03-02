import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
 python nearest_neighbors.py --input matching_source.csv --output nearest_neighbors_output.csv --n-neighbors 5

'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

def _find_k_nearest(coords: np.ndarray, k_neighbors_excl_self: int):
    """
    Return (indices, distances) arrays of shape (n_rows, k_neighbors_excl_self),
    excluding self-match.
    """
    k_query = k_neighbors_excl_self + 1

    # Fast path: SciPy cKDTree
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(coords)
        distances, indices = tree.query(coords, k=k_query, workers=-1)
        if k_query == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        return indices[:, 1:], distances[:, 1:]
    except Exception:
        pass

    # Fallback: scikit-learn KDTree
    try:
        from sklearn.neighbors import KDTree  # type: ignore

        tree = KDTree(coords)
        distances, indices = tree.query(coords, k=k_query, return_distance=True)
        return indices[:, 1:], distances[:, 1:]
    except Exception:
        pass

    # Last resort: chunked numpy brute force (memory-safe, slower)
    n = coords.shape[0]
    indices = np.empty((n, k_neighbors_excl_self), dtype=np.int64)
    distances = np.empty((n, k_neighbors_excl_self), dtype=np.float64)

    chunk_size = 512
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = coords[start:end]  # (c,2)

        # Squared Euclidean distances: (c,n)
        diff = chunk[:, None, :] - coords[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)

        # Select k smallest distances per row efficiently
        local_idx = np.argpartition(d2, kth=k_query - 1, axis=1)[:, :k_query]
        local_d2 = np.take_along_axis(d2, local_idx, axis=1)

        # Sort selected neighbors by distance
        order = np.argsort(local_d2, axis=1)
        sorted_idx = np.take_along_axis(local_idx, order, axis=1)
        sorted_d2 = np.take_along_axis(local_d2, order, axis=1)

        indices[start:end] = sorted_idx[:, 1:]
        distances[start:end] = np.sqrt(sorted_d2[:, 1:])

    return indices, distances


def _select_non_self_id_neighbors(
    ids: np.ndarray,
    indices: np.ndarray,
    distances: np.ndarray,
    k_neighbors_excl_self: int,
):
    """
    From candidate neighbors (including self row), keep the first k neighbors
    where matched_id != source_id.
    """
    n = len(ids)
    out_idx = np.empty((n, k_neighbors_excl_self), dtype=np.int64)
    out_dist = np.empty((n, k_neighbors_excl_self), dtype=np.float64)

    source_ids = ids[:, None]
    candidate_ids = ids[indices]
    valid = candidate_ids != source_ids

    enough = valid.sum(axis=1) >= k_neighbors_excl_self
    if not np.all(enough):
        missing = int((~enough).sum())
        raise ValueError(
            f"Not enough non-self-id neighbors for {missing} rows. "
            "Increase candidate query size."
        )

    for i in range(n):
        good = np.flatnonzero(valid[i])[:k_neighbors_excl_self]
        out_idx[i] = indices[i, good]
        out_dist[i] = distances[i, good]

    return out_idx, out_dist


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute nearest neighbors for each row using easting/northing coordinates. "
            "Output includes nearest N neighbors (self-match excluded)."
        )
    )
    parser.add_argument(
        "--input",
        default="matching_source.csv",
        help="Input CSV path (default: matching_source.csv)",
    )
    parser.add_argument(
        "--output",
        default="nearest_neighbors_output.csv",
        help="Output CSV path (default: nearest_neighbors_output.csv)",
    )
    parser.add_argument(
        "--n-neighbors",
        type=int,
        default=5,
        help="Number of nearest neighbors excluding self (default: 5)",
    )

    args = parser.parse_args()

    if args.n_neighbors < 0:
        raise ValueError("--n-neighbors must be >= 0")

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    required_cols = {"id", "easting", "northing"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    coords = df[["easting", "northing"]].to_numpy(dtype=np.float64)
    ids = df["id"].to_numpy()
    phases = (
        df["phase"].to_numpy()
        if "phase" in df.columns
        else np.full(len(df), "", dtype=object)
    )
    eastings = df["easting"].to_numpy()
    northings = df["northing"].to_numpy()

    k = args.n_neighbors
    # Prefer KDTree-backed querying so we can over-query and then filter out
    # same-id matches (important when source contains duplicate ids).
    n_rows = len(df)
    k_query = min(n_rows, max(16, k + 8))
    indices = None
    distances = None

    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(coords)
        while True:
            raw_dist, raw_idx = tree.query(coords, k=k_query, workers=-1)
            if k_query == 1:
                raw_dist = raw_dist[:, None]
                raw_idx = raw_idx[:, None]
            try:
                indices, distances = _select_non_self_id_neighbors(
                    ids, raw_idx, raw_dist, k
                )
                break
            except ValueError:
                if k_query >= n_rows:
                    raise
                k_query = min(n_rows, k_query * 2)
    except Exception:
        try:
            from sklearn.neighbors import KDTree  # type: ignore

            tree = KDTree(coords)
            while True:
                raw_dist, raw_idx = tree.query(coords, k=k_query, return_distance=True)
                try:
                    indices, distances = _select_non_self_id_neighbors(
                        ids, raw_idx, raw_dist, k
                    )
                    break
                except ValueError:
                    if k_query >= n_rows:
                        raise
                    k_query = min(n_rows, k_query * 2)
        except Exception:
            # Fall back to previous generic method (self-row excluded). This path
            # may still include same-id matches if duplicate ids exist.
            indices, distances = _find_k_nearest(coords, k)

    source_row = np.repeat(np.arange(n_rows), k)
    rank = np.tile(np.arange(1, k + 1), n_rows)
    neighbor_row = indices.reshape(-1)
    dist_flat = distances.reshape(-1)

    out = pd.DataFrame(
        {
            "id": ids[source_row],
            "phase": phases[source_row],
            "easting": eastings[source_row],
            "northing": northings[source_row],
            "matched_id": ids[neighbor_row],
            "distance_away": dist_flat,
            "distance_order": rank,
        }
    )

    out.to_csv(args.output, index=False)

    print(f"Wrote {len(out):,} rows to {args.output}")
    print("Rows per input id:", k)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise
