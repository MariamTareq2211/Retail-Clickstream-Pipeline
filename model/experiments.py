"""EASE and SASRec, compared with the current hybrid under the same protocol (seen items excluded)."""
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from model import hybrid as h

DEV = "cuda" if torch.cuda.is_available() else "cpu"
K, L = 100, 50                       # candidates per source, sequence length
torch.manual_seed(42); rng = np.random.default_rng(42)


def seen_of(user):
    return h.X.indices[h.X.indptr[user]:h.X.indptr[user + 1]]


def rank(users, score_fn, items, batch=256):
    """score_fn(users) -> (batch, len(items)) tensor. Returns item rows, -1 padded."""
    col = np.full(h.n, -1); col[items] = np.arange(len(items))
    out = np.full((len(users), K), -1)
    for s in range(0, len(users), batch):
        b = users[s:s + batch]
        scores = score_fn(b).float()
        for j, user in enumerate(b):
            c = col[seen_of(user)]
            scores[j, torch.as_tensor(c[c >= 0], device=DEV)] = -torch.inf
        val, idx = scores.topk(min(K, len(items)), dim=1)
        idx, ok = items[idx.cpu().numpy()], torch.isfinite(val).cpu().numpy()
        out[s:s + len(b), :idx.shape[1]] = np.where(ok, idx, -1)
    return out


# ---------------- EASE ----------------
class Ease:
    def __init__(self, n_items=15000):
        count = np.asarray(h.X.sum(axis=0)).ravel()
        self.items = np.argsort(-count, kind="stable")[:n_items]
        self.Xn = h.X[:, self.items].tocsr()
        self.gram = (self.Xn.T @ self.Xn).toarray().astype(np.float32)

    def fit(self, lam):
        G = torch.tensor(self.gram, device=DEV)
        G.diagonal().add_(lam)
        inv = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G
        B = -inv / inv.diagonal()
        B.fill_diagonal_(0)
        self.B = B
        return self

    def lists(self, users):
        def score(b):
            x = torch.tensor(self.Xn[b].toarray(), device=DEV)
            s = x @ self.B
            return s.masked_fill(s <= 0, -torch.inf)
        return rank(users, score, self.items)


# ---------------- SASRec ----------------
class Net(nn.Module):
    def __init__(self, n_items, d=64):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos = nn.Embedding(L, d)
        layer = nn.TransformerEncoderLayer(d, 2, d * 4, 0.2, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.item.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, x):           # right-padded, so the causal mask also hides padding
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        z = self.item(x) + self.pos.weight[:T]
        return self.norm(self.enc(z, mask=mask))


class SasRec:
    def __init__(self, n_items=50000):
        count = np.asarray(h.X.sum(axis=0)).ravel()
        self.items = np.argsort(-count, kind="stable")[:n_items]
        token = np.zeros(h.n, np.int64); token[self.items] = np.arange(1, len(self.items) + 1)
        t = pd.DataFrame({"u": h.upos.get_indexer(h.tr.user_key), "ts": h.tr.event_ts,
                          "i": token[h.pos.get_indexer(h.tr.product_id)]})
        t = t[t.i > 0].sort_values(["u", "ts"], kind="stable")
        t = t[(t.u != t.u.shift()) | (t.i != t.i.shift())]          # collapse repeats
        t = t.groupby("u").tail(L + 1)
        users, start, length = np.unique(t.u.to_numpy(), return_index=True, return_counts=True)
        self.seq = np.zeros((h.nu, L + 1), np.int32)
        self.len = np.zeros(h.nu, np.int64)
        col = np.arange(len(t)) - np.repeat(start, length)
        self.seq[t.u.to_numpy(), col] = t.i.to_numpy()
        self.len[users] = length
        self.train_users = users[length >= 2]
        self.net = Net(len(self.items)).to(DEV)

    def fit(self, val_users, val_truth, epochs=12, batch=256, negatives=2048, patience=2):
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=0.01)
        best, state, bad = -1.0, None, 0
        for epoch in range(1, epochs + 1):
            self.net.train(); order = rng.permutation(self.train_users); total = 0.0; steps = 0
            for s in range(0, len(order), batch):
                seq = torch.tensor(self.seq[order[s:s + batch]], device=DEV, dtype=torch.long)
                x, y = seq[:, :-1], seq[:, 1:]
                keep = y > 0
                z = self.net(x)[keep]; y = y[keep]
                neg = torch.randint(1, len(self.items) + 1, (negatives,), device=DEV)
                pos_logit = (z * self.net.item(y)).sum(-1, keepdim=True)
                neg_logit = (z @ self.net.item(neg).T).masked_fill(y[:, None] == neg[None, :], -1e4)
                logits = torch.cat([pos_logit, neg_logit], 1)
                loss = F.cross_entropy(logits, torch.zeros(len(y), dtype=torch.long, device=DEV))
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item(); steps += 1
            score = h.ev(self.lists(val_users), val_users, val_truth)["recall"]
            print(f"epoch {epoch}: loss {total / steps:.3f} | val recall@10 {score}", flush=True)
            if score > best:
                best, bad = score, 0
                state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        self.net.load_state_dict(state)
        return self

    @torch.no_grad()
    def lists(self, users):
        self.net.eval()
        emb = self.net.item.weight[1:]

        def score(b):
            x = torch.tensor(self.seq[b], device=DEV, dtype=torch.long)
            n = np.clip(self.len[b], 1, L)
            start = np.maximum(self.len[b] - L, 0)                  # keep the most recent L items
            idx = torch.as_tensor(start[:, None] + np.arange(L)[None, :], device=DEV)
            z = self.net(x.gather(1, idx))
            last = z[torch.arange(len(b), device=DEV), torch.as_tensor(n - 1, device=DEV)]
            out = last @ emb.T
            out[torch.as_tensor(self.len[b] == 0, device=DEV)] = -torch.inf
            return out
        return rank(users, score, self.items)


# ---------------- comparison ----------------
def tune(sources, users, truth):
    """Coordinate search over fusion weights, on validation only."""
    w = {name: {"content": .25, "item_cf": .5, "popular": .5}.get(name, 0) for name in sources}
    score = lambda ws: h.ev(h.fuse([sources[s] for s in ws], list(ws.values())), users, truth)["recall"]
    best = score(w)
    for _ in range(2):
        for name in w:
            for value in (0, .25, .5, 1, 2):
                trial = {**w, name: value}
                if any(trial.values()) and (s := score(trial)) > best:
                    best, w = s, trial
    return w


def run(ease_items=15000, lambdas=(100, 300, 1000), sas_items=50000, epochs=12,
        n_val=6000, n_test=15000):
    vu, VT = h.truth(h.va, n_val, 1)
    tu, TT = h.truth(h.te, n_test, 2)

    ease = Ease(ease_items)
    scores = {}
    for lam in lambdas:
        scores[lam] = h.ev(ease.fit(lam).lists(vu), vu, VT)["recall"]
        print(f"EASE lambda={lam}: val recall@10 {scores[lam]}", flush=True)
    ease.fit(max(scores, key=scores.get))
    sas = SasRec(sas_items).fit(vu, VT, epochs=epochs)

    def sources(users):
        return {"content": h.content(users), "item_cf": h.cf(users), "popular": h.popular(users, h.pop24),
                "ease": ease.lists(users), "sasrec": sas.lists(users)}
    V, T = sources(vu), sources(tu)
    base = ["content", "item_cf", "popular"]
    rows = {name: h.ev(T[name], tu, TT) for name in ("ease", "sasrec")}
    rows["current hybrid"] = h.ev(h.fuse([T[s] for s in base], [.25, .5, .5]), tu, TT)
    for name, extra in [("tuned hybrid", []), ("+ease", ["ease"]), ("+sasrec", ["sasrec"]), ("+both", ["ease", "sasrec"])]:
        w = tune({s: V[s] for s in base + extra}, vu, VT)
        rows[name] = h.ev(h.fuse([T[s] for s in w], list(w.values())), tu, TT)
        print(name, "weights:", w, flush=True)
    torch.save({"state": sas.net.state_dict(), "items": sas.items}, "data/sasrec.pt")
    result = pd.DataFrame(rows).T
    result.to_csv("model/artifacts/module3/experiments.csv")
    return result
