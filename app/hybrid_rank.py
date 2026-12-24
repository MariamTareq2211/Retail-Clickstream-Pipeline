"""Hybrid ranking for serving: content + item-item CF + recent popularity (rank fusion)."""
import numpy as np, pandas as pd, scipy.sparse as sp
from model.core.paths import resolve_path

DIR = "model/artifacts/hybrid"
W_CONTENT, W_CF, W_POP = 0.25, 0.5, 0.5     # selected on the validation split
# used when the precomputed EASE / SASRec lists exist: content, cf, popular, ease, sasrec
FULL = (0.25, 0.5, 1.0, 1.0, 0.25)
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


def build_neural(lam=1000, max_users=None):
    """Precompute EASE and SASRec top lists (GPU). Run after build() and experiments.run()."""
    import torch
    from model import experiments as ex, hybrid as h

    ease = ex.Ease().fit(lam)
    ckpt = torch.load("data/sasrec.pt", map_location=ex.DEV, weights_only=False)
    sas = ex.SasRec(len(ckpt["items"]))
    if not np.array_equal(sas.items, ckpt["items"]):
        raise ValueError("SASRec weights are stale: run experiments.run() again.")
    sas.net.load_state_dict(ckpt["state"])

    users = np.arange(h.nu if max_users is None else max_users)
    lists = {}
    for name, model in (("ease", ease), ("sasrec", sas)):
        out = np.full((h.nu, POOL), -1, np.int32)
        for start in range(0, len(users), 20000):
            batch = users[start:start + 20000]
            out[batch] = model.lists(batch)[:, :POOL]
            print(f"{name}: {batch[-1] + 1:,}/{len(users):,}", flush=True)
        lists[name] = out
    np.savez(resolve_path(DIR) / "neural.npz", **lists)

    # measure exactly what is served and record it for the dashboard
    tu, truth = h.truth(h.te, 15000, 2)
    tu = tu[tu < len(users)]
    sources = [h.content(tu), h.cf(tu), h.popular(tu, h.pop24), lists["ease"][tu], lists["sasrec"][tu]]
    row = h.ev(h.fuse(sources, FULL), tu, truth)
    table = resolve_path("model/artifacts/module3/baseline_comparison_after.csv")
    result = pd.read_csv(table, index_col=0) if table.exists() else pd.DataFrame(columns=list(row))
    result.loc["hybrid"] = pd.Series(row)
    result.to_csv(table)
    print(result)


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
        self.neural = None
        extra = path / "neural.npz"
        # ignore lists that are older than the current training run
        if extra.exists() and extra.stat().st_mtime >= (path / "item_sim.npz").stat().st_mtime:
            data = np.load(extra)
            if data["ease"].shape[0] == self.W.shape[0]:
                self.neural = (data["ease"], data["sasrec"])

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
        lists = [
            _top(np.where(allowed, content, 0), np.arange(len(content))),
            _top(cf.data[keep], cf.indices[keep]),
            self.popular[allowed[self.popular]][:POOL],
        ]
        weights = (W_CONTENT, W_CF, W_POP)
        if self.neural is not None:
            for table in self.neural:
                row = table[user_row]
                row = row[row >= 0]
                lists.append(row[allowed[row]])
            weights = FULL
        out = np.zeros(len(content))
        for weight, ranked in zip(weights, lists):
            out[ranked] += weight / (10 + np.arange(len(ranked)))
        return out / (sum(weights) / 10)
