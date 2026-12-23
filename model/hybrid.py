"""Baselines + item-item CF + hybrid, same protocol as module3 (seen items excluded)."""
import gc
import numpy as np, pandas as pd, scipy.sparse as sp

A = "model/artifacts/"
tr,va,te=[pd.read_parquet(A+f'module1/splits/{s}.parquet') for s in ('train','val','test')]
ii=pd.read_parquet(A+'module2/item_index.parquet').sort_values('item_row'); pos=pd.Index(ii.product_id)
ui=pd.read_parquet(A+'module2/user_index.parquet'); ukey=ui.sort_values(ui.columns[-1]).user_key.to_numpy(); upos=pd.Index(ukey)
I=sp.load_npz(A+'module2/item_matrix.npz').tocsr().astype(np.float32); P=sp.load_npz(A+'module2/profiles.npz').tocsr().astype(np.float32)
n=len(ii); nu=len(ukey)
u=upos.get_indexer(tr.user_key); it=pos.get_indexer(tr.product_id)
w=tr.event_type_key.map({1:0.218561,2:1.76313,4:1.0}).to_numpy()
age=(tr.event_ts.max()-tr.event_ts).dt.total_seconds().to_numpy()/3600
W=sp.csr_matrix((w*np.exp(-0.01*age),(u,it)),shape=(nu,n),dtype=np.float32)
X=sp.csr_matrix((np.ones(len(u),np.float32),(u,it)),shape=(nu,n)); X.data[:]=1
C=(X.T@X).tocsr(); d=np.sqrt(C.diagonal()); d[d==0]=1
C.setdiag(0); C.eliminate_zeros(); D=sp.diags((1/d).astype(np.float32)); S=(D@C@D).tocsr(); del C; gc.collect()
pop=np.bincount(it,minlength=n)
last=(age<=24); pop24=np.bincount(it[last],minlength=n)
def truth(df,N,seed):
    df=df[df.user_key.isin(upos)]
    g=pd.DataFrame({'u':upos.get_indexer(df.user_key),'i':pos.get_indexer(df.product_id)}).drop_duplicates()
    seen=np.asarray(X[g.u.to_numpy(),g.i.to_numpy()]).ravel()>0
    g=g[~seen]; users=np.sort(g.u.unique()); users=np.random.default_rng(seed).choice(users,min(N,len(users)),replace=False)
    g=g[g.u.isin(users)]; return users,{k:set(v) for k,v in g.groupby('u').i}
K=100
def top_dense(users,fn):
    out=np.full((len(users),K),-1)
    for s in range(0,len(users),128):
        b=users[s:s+128]; M=fn(b)
        for j,x in enumerate(b):
            r=M[j]; r[X.indices[X.indptr[x]:X.indptr[x+1]]]=-1
            c=np.argpartition(r,-K)[-K:]; c=c[np.argsort(-r[c],kind='stable')]; c=c[r[c]>0]; out[s+j,:len(c)]=c
    return out
def content(users):
    IT=I.T.tocsr(); return top_dense(users,lambda b:(P[b]@IT).toarray())
def popular(users,cnt):
    order=np.argsort(-cnt,kind='stable')[:3000]; out=np.full((len(users),K),-1)
    for j,x in enumerate(users):
        s=set(X.indices[X.indptr[x]:X.indptr[x+1]]); c=[i for i in order[:K+len(s)] if i not in s][:K]; out[j,:len(c)]=c
    return out
def cf(users):
    out=np.full((len(users),K),-1)
    for s in range(0,len(users),1000):
        b=users[s:s+1000]; M=(W[b]@S).tocsr()
        for j,x in enumerate(b):
            idx=M.indices[M.indptr[j]:M.indptr[j+1]]; val=M.data[M.indptr[j]:M.indptr[j+1]]
            keep=~np.isin(idx,X.indices[X.indptr[x]:X.indptr[x+1]]); idx,val=idx[keep],val[keep]
            o=np.argsort(-val,kind='stable')[:K]; out[s+j,:len(o)]=idx[o]
    return out
def fuse(lists,ws):
    out=np.full((len(lists[0]),K),-1)
    for j in range(len(out)):
        sc={}
        for L,a in zip(lists,ws):
            if a==0: continue
            for r,i in enumerate(L[j]):
                if i<0: break
                sc[i]=sc.get(i,0)+a/(10+r)
        c=sorted(sc,key=sc.get,reverse=True)[:K]; out[j,:len(c)]=c
    return out
def ev(R,users,T,k=10):
    rec=hit=mrr=0; cov=set()
    for j,x in enumerate(users):
        L=[i for i in R[j,:k] if i>=0]; cov.update(L); t=T[x]; m=[i in t for i in L]
        if any(m): hit+=1; rec+=sum(m)/len(t); mrr+=1/(m.index(True)+1)
    N=len(users); return dict(recall=round(100*rec/N,3),hit=round(100*hit/N,3),mrr=round(100*mrr/N,3),cov=round(100*len(cov)/n,2))

def run(n_val=6000, n_test=15000):
    vu, VT = truth(va, n_val, 1); tu, TT = truth(te, n_test, 2)
    lists = lambda u: [content(u), cf(u), popular(u, pop24), popular(u, pop)]
    V = lists(vu)
    grid = [(a, b, c) for a in (0, .25, .5, 1, 2) for b in (.5, 1, 2) for c in (0, .1, .25, .5)]
    best = max(grid, key=lambda g: ev(fuse(V[:3], g), vu, VT)["recall"])   # tuned on VALIDATION only
    T = lists(tu)
    rows = {name: ev(R, tu, TT) for name, R in zip(["content", "item_cf", "popular_24h", "popular_all"], T)}
    rows["hybrid"] = ev(fuse(T[:3], best), tu, TT)
    print("hybrid weights (content, item_cf, popular_24h):", best)
    return pd.DataFrame(rows).T
