"""LightGBM re-ranker over the candidates of all five sources. Trained on validation, scored on test."""
import numpy as np, pandas as pd, scipy.sparse as sp, torch, lightgbm as lgb
from model import hybrid as h
from model import experiments as ex

NAMES = ["content", "item_cf", "popular", "ease", "sasrec"]
FUSION = [.25, .5, 1, 1, .25]                       # the "+both" weights
FEATURES = ([f"rr_{s}" for s in NAMES] + ["n_sources", "pop_all", "pop_24h", "category_share",
            "brand_share", "price_gap", "history_len"])


def side_data():
    items = pd.read_parquet(h.A + "module2/item_index.parquet").sort_values("item_row")
    d = pd.read_parquet("data/dim_product_clean.parquet").drop_duplicates("product_id").set_index("product_id")
    d = d.reindex(items.product_id)
    out = {}
    for col in ("category_id", "brand"):
        values = d[col].astype(str)
        codes = pd.factorize(values)[0]
        known = (~values.isin(["Unknown", "nan", "None"])).to_numpy()
        onehot = sp.csr_matrix((known.astype(np.float32), (np.arange(h.n), codes)), shape=(h.n, codes.max() + 1))
        counts = (h.X @ onehot).tocsr()
        out[col] = (codes, counts, np.asarray(counts.sum(axis=1)).ravel())
    price = np.log1p(np.nan_to_num(d.base_price.to_numpy(dtype=np.float64)))
    length = np.asarray(h.X.sum(axis=1)).ravel()
    out["price"] = (price, np.asarray(h.X @ price).ravel() / np.maximum(length, 1))
    out["length"] = length
    return out


def features(user, lists, side):
    cand = np.unique(np.concatenate(lists)); cand = cand[cand >= 0]
    F = np.zeros((len(cand), len(FEATURES)), np.float32)
    for j, row in enumerate(lists):
        row = row[row >= 0]
        F[np.searchsorted(cand, row), j] = 1 / (10 + np.arange(len(row)))
    F[:, 5] = (F[:, :5] > 0).sum(1)
    F[:, 6] = np.log1p(h.pop[cand]); F[:, 7] = np.log1p(h.pop24[cand])
    for col, key in ((8, "category_id"), (9, "brand")):
        codes, counts, total = side[key]
        row = np.zeros(counts.shape[1], np.float32)
        a, b = counts.indptr[user], counts.indptr[user + 1]
        row[counts.indices[a:b]] = counts.data[a:b]
        F[:, col] = row[codes[cand]] / max(total[user], 1)
    price, mean = side["price"]
    F[:, 10] = price[cand] - mean[user]
    F[:, 11] = np.log1p(side["length"][user])
    return cand, F


def training_table(users, truth, lists, side, rng, negatives=100):
    X, y, groups = [], [], []
    for j, user in enumerate(users):
        cand, F = features(user, [L[j] for L in lists], side)
        label = np.isin(cand, list(truth[user]))
        if not label.any():
            continue
        neg = np.flatnonzero(~label)
        keep = np.concatenate([np.flatnonzero(label), rng.choice(neg, min(negatives, len(neg)), replace=False)])
        X.append(F[keep]); y.append(label[keep].astype(np.int8)); groups.append(len(keep))
    return np.vstack(X), np.concatenate(y), groups


def run(n_train=30000, n_test=15000, ease_items=15000, lam=1000):
    rng = np.random.default_rng(7)
    ease = ex.Ease(ease_items).fit(lam)
    ckpt = torch.load("data/sasrec.pt", map_location=ex.DEV, weights_only=False)
    sas = ex.SasRec(len(ckpt["items"]))
    assert np.array_equal(sas.items, ckpt["items"]), "data changed: run experiments.run() again"
    sas.net.load_state_dict(ckpt["state"])
    side = side_data()

    def sources(users):
        return [h.content(users), h.cf(users), h.popular(users, h.pop24), ease.lists(users), sas.lists(users)]

    vu, VT = h.truth(h.va, n_train, 3)
    X, y, groups = training_table(vu, VT, sources(vu), side, rng)
    cut = int(len(groups) * 0.85); rows = sum(groups[:cut])
    model = lgb.LGBMRanker(objective="lambdarank", n_estimators=600, learning_rate=0.03,
                           num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(X[:rows], y[:rows], group=groups[:cut], eval_set=[(X[rows:], y[rows:])],
              eval_group=[groups[cut:]], eval_at=[10],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)])
    del X, y

    tu, TT = h.truth(h.te, n_test, 2)
    T = sources(tu)
    ranked = np.full((len(tu), ex.K), -1)
    for j, user in enumerate(tu):
        cand, F = features(user, [L[j] for L in T], side)
        order = np.argsort(-model.predict(F), kind="stable")[:ex.K]
        ranked[j, :len(order)] = cand[order]
    result = pd.DataFrame({"+both (fixed weights)": h.ev(h.fuse(T, FUSION), tu, TT),
                           "re-ranker": h.ev(ranked, tu, TT)}).T
    model.booster_.save_model("data/reranker.txt")
    result.to_csv("model/artifacts/module3/reranker.csv")
    print(pd.Series(model.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False).round())
    return result
