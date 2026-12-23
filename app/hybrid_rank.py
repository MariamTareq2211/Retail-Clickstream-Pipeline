"""Hybrid ranking for serving: content + item-item CF + recent popularity (rank fusion)."""
import numpy as np, pandas as pd, scipy.sparse as sp
from model.core.paths import resolve_path

DIR = "model/artifacts/hybrid"
W_CONTENT, W_CF, W_POP = 0.25, 0.5, 0.5     # selected on the validation split
EVENT_W = {1: 0.218561, 2: 1.76313, 4: 1.0}
POOL, NEIGHBOURS = 100, 100


def build():
    """Run after module1 + module2. Writes the three hybrid artefacts from the TRAIN split."""
    out = resolve_path(DIR); out.mkdir(parents=True, exist_ok=True)
    art = resolve_path("model/artifacts")
    tr = pd.read_parquet(art / "module1/splits/train.parquet")
    items = pd.read_parquet(art / "module2/item_index.parquet").sort_values("item_row")
    users = pd.read_parquet(art / "module2/user_index.parquet").sort_values("user_row")
    u = pd.Index(users.user_key).get_indexer(tr.user_key)
    i = pd.Index(items.product_id).get_indexer(tr.product_id)
    n, nu = len(items), len(users)
    age = (tr.event_ts.max() - tr.event_ts).dt.total_seconds().to_numpy() / 3600
    weights = tr.event_type_key.map(EVENT_W).to_numpy() * np.exp(-0.01 * age)
    W = sp.csr_matrix((weights, (u, i)), shape=(nu, n), dtype=np.float32)
    X = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(nu, n)); X.data[:] = 1
    C = (X.T @ X).tocsr()
    d = np.sqrt(C.diagonal()); d[d == 0] = 1
    C.setdiag(0); C.eliminate_zeros()
    D = sp.diags((1 / d).astype(np.float32))
    S = (D @ C @ D).tocsr()
    for r in range(n):                      # keep the strongest neighbours only
        row = S.data[S.indptr[r]:S.indptr[r + 1]]
        if len(row) > NEIGHBOURS:
            row[row < np.partition(row, -NEIGHBOURS)[-NEIGHBOURS]] = 0
    S.eliminate_zeros()
    pop = np.bincount(i[age <= 24], minlength=n)
    sp.save_npz(out / "user_items.npz", W)
    sp.save_npz(out / "item_sim.npz", S)
    np.savez(out / "popularity.npz", pop=pop)
    print("saved to", out, "| neighbour pairs:", f"{S.nnz:,}")


def _top(values, idx):
    keep = values > 0
    values, idx = values[keep], idx[keep]
    return idx[np.argsort(-values, kind="stable")[:POOL]]


class HybridRanker:
    def __init__(self, path):
        self.W = sp.load_npz(path / "user_items.npz").tocsr()
        self.S = sp.load_npz(path / "item_sim.npz").tocsr()
        pop = np.load(path / "popularity.npz")["pop"]
        order = np.argsort(-pop, kind="stable")
        self.popular = order[pop[order] > 0]

    @classmethod
    def load_if_exists(cls, n_users, n_items):
        path = resolve_path(DIR)
        if not (path / "item_sim.npz").exists():
            return None
        ranker = cls(path)
        if ranker.W.shape != (n_users, n_items):
            raise ValueError("Hybrid artefacts are stale: rebuild them after training.")
        return ranker

    def popularity_scores(self, allowed):
        """Cold-start fallback: most popular allowed items, scored in (0, 1]."""
        out = np.zeros(len(allowed))
        ranked = self.popular[allowed[self.popular]][:POOL]
        out[ranked] = 10 / (10 + np.arange(len(ranked)))
        return out

    def scores(self, user_row, content, allowed):
        """Dense score vector in [0, 1]; zero means not recommended."""
        cf = (self.W[user_row] @ self.S).tocsr()
        keep = allowed[cf.indices]
        lists = (
            (W_CONTENT, _top(np.where(allowed, content, 0), np.arange(len(content)))),
            (W_CF, _top(cf.data[keep], cf.indices[keep])),
            (W_POP, self.popular[allowed[self.popular]][:POOL]),
        )
        out = np.zeros(len(content))
        for weight, ranked in lists:
            out[ranked] += weight / (10 + np.arange(len(ranked)))
        return out / ((W_CONTENT + W_CF + W_POP) / 10)
