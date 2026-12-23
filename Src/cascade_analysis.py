"""TF-IDF -> full mBERT cascade (exploratory, Section IV-I of the J1 paper).

Simulated from the stored test predictions of the full model S12; no neural training.
    python3 Src/cascade_analysis.py path/to/amazon-massive-dataset-1.1.tar.gz
Sentiment data are downloaded from GitHub exactly as in the notebook's data cell.
Outputs (Hasil_Massive/): cascade_tfidf_mbert_trainrule.csv, _trainrule_per_seed.csv, _fixed_tau.csv,
    cascade_saving_length_weighted.csv (saving weighted by encoder FLOPs, word count as token proxy)
"""
import gzip, io, json, re, sys, tarfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / 'Hasil_Massive'
RM = json.load(gzip.open(OUT / 'results_e1c_mbert_massive.json.gz')); RS = json.load(open(ROOT / 'Hasil' / 'results_e1c_mbert.json'))
LANGS = ['ID', 'EN', 'MS']; CGRID = [0.1, 0.3, 1, 3, 10, 30, 100]

LOC = {'ID': 'id-ID', 'EN': 'en-US', 'MS': 'ms-MY'}; raw = {}
with tarfile.open(sys.argv[1]) as tf:
    for l, loc in LOC.items():
        m = next(x for x in tf.getmembers() if x.name.endswith('/' + loc + '.jsonl') or x.name == loc + '.jsonl')
        raw[l] = pd.DataFrame([json.loads(s) for s in tf.extractfile(m).read().decode('utf-8').splitlines()])[['id', 'partition', 'scenario', 'utt']]
        raw[l]['id'] = raw[l]['id'].astype(str)
SC = {s: i for i, s in enumerate(sorted(raw['EN'].scenario.unique()))}
ids_tr = sorted(raw['EN'].loc[raw['EN'].partition == 'train', 'id']); keep = set(np.random.default_rng(42).choice(ids_tr, 3000, replace=False).tolist())
VALN = {'ID': 76, 'EN': 76, 'MS': 294}; DM = {}
for l, d in raw.items():
    tr = d[(d.partition == 'train') & d.id.isin(keep)]; va = d[d.partition == 'dev']; te = d[d.partition == 'test']
    o = sorted(va.id.tolist()); o = [o[i] for i in np.random.default_rng(123).permutation(len(o))]; va = va[va.id.isin(set(o[:VALN[l]]))]
    DM[l] = (tr.utt.tolist(), tr.scenario.map(SC).tolist(), va.utt.tolist(), va.scenario.map(SC).tolist(), te.utt.tolist(), te.scenario.map(SC).tolist())
    assert DM[l][5] == RM['_meta'][l]['y']

LAB = {'negative': 0, 'positive': 1}
def rd(u): return pd.read_csv(io.BytesIO(urllib.request.urlopen(u, timeout=90).read()))
NU = 'https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment'
def nus(lang):
    p = {sp: rd(f'{NU}/{lang}/{sp}.csv') for sp in ['train', 'valid', 'test']}; p = {k: v[v.label != 'neutral'].reset_index(drop=True) for k, v in p.items()}
    return tuple(x for sp in ['train', 'valid', 'test'] for x in (p[sp].text.tolist(), p[sp].label.map(LAB).tolist()))
def mal(g):
    g = g.copy(); g['label'] = g.label.str.lower().str.strip(); g = g.drop_duplicates(subset='text', keep='first').reset_index(drop=True)
    a, t = train_test_split(g, test_size=0.2, stratify=g.label, random_state=42); a, v = train_test_split(a, test_size=0.1, stratify=a.label, random_state=42)
    return tuple(x for z in (a, v, t) for x in (z.text.tolist(), z.label.map(LAB).tolist()))
DS = {'ID': nus('indonesian'), 'EN': nus('english'),
      'MS': mal(rd('https://raw.githubusercontent.com/asrafulsyifaa/Malay-Dataset/master/sentiment/news-sentiment/sentiment-data-v2.csv'))}
for l in LANGS: assert DS[l][5] == RS['_meta'][l]['y'], l

def tfidf_fit(trX, trY, vaX, vaY):
    best = None
    for C in CGRID:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = vec.fit_transform(trX)
        clf = LogisticRegression(C=C, max_iter=5000, random_state=0).fit(X, trY)
        v = (clf.predict(vec.transform(vaX)) == np.array(vaY)).mean()
        if best is None or v > best[0]: best = (v, C, vec, clf)
    return best
def oof_conf(trX, trY, C):
    trY = np.array(trY); conf = np.zeros(len(trY)); ok = np.zeros(len(trY))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(trX, trY):
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = vec.fit_transform([trX[i] for i in a])
        clf = LogisticRegression(C=C, max_iter=5000, random_state=0).fit(X, trY[a]); P = clf.predict_proba(vec.transform([trX[i] for i in b]))
        conf[b] = P.max(1); ok[b] = (clf.classes_[P.argmax(1)] == trY[b])
    return conf, ok
TAUS = np.round(np.arange(0.0, 1.0001, 0.01), 2)
def pick_tau(conf, ok, target):
    for t in TAUS:
        acc = ok[conf >= t]
        if len(acc) == 0 or acc.mean() >= target: return t
    return 1.01

rng = np.random.default_rng(0); rng2 = np.random.default_rng(1); rows, perseed, fixed = [], [], []
for task, DD, R in [('MASSIVE', DM, RM), ('Sentiment', DS, RS)]:
    for l in LANGS:
        trX, trY, vaX, vaY, teX, teY = DD[l]; y = np.array(teY)
        v, C, vec, clf = tfidf_fit(trX, trY, vaX, vaY)
        Pt = clf.predict_proba(vec.transform(teX)); ct = Pt.max(1); pt = clf.classes_[Pt.argmax(1)]
        conf, okk = oof_conf(trX, trY, C); okc, okf = [], []
        for s, ent in R[l].items():
            full = ent['S12']['configs']['S12']; f = np.array(full['preds'])
            t = pick_tau(conf, okk, full['val_acc']); r = ct < t; casc = np.where(r, f, pt)
            okc.append((casc == y).astype(float)); okf.append((f == y).astype(float))
            perseed.append(dict(task=task, lang=l, seed=s, tau=t, routed=r.mean(), saving=1 - r.mean(), d=100 * ((casc == y).mean() - (f == y).mean())))
        okc = np.array(okc); okf = np.array(okf); dv = okc.mean(0) - okf.mean(0)
        b = dv[rng.integers(0, len(y), (2000, len(y)))].mean(1) * 100
        ps = pd.DataFrame([p for p in perseed if p['task'] == task and p['lang'] == l])
        rows.append(dict(task=task, lang=l, C=C, tau_median=ps.tau.median(), saving_mean=100 * ps.saving.mean(), saving_sd=100 * ps.saving.std(),
                         full_acc=okf.mean(), cascade_acc=okc.mean(), d=dv.mean() * 100, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                         seeds_ok=int(((ps.saving >= 0.25) & (ps.d >= -3)).sum()), n_seeds=len(ps)))
for task, DD, R in [('MASSIVE', DM, RM), ('Sentiment', DS, RS)]:
    for l in LANGS:
        trX, trY, vaX, vaY, teX, teY = DD[l]; y = np.array(teY)
        v, C, vec, clf = tfidf_fit(trX, trY, vaX, vaY); Pt = clf.predict_proba(vec.transform(teX)); ct = Pt.max(1); pt = clf.classes_[Pt.argmax(1)]
        F = np.array([np.array(ent['S12']['configs']['S12']['preds']) for ent in R[l].values()]); okf = (F == y).astype(float)
        idx = rng2.integers(0, len(y), (2000, len(y)))
        for t in [0.5, 0.7, 0.9]:
            r = ct < t; okc = (np.where(r[None, :], F, pt[None, :]) == y).astype(float); dv = okc.mean(0) - okf.mean(0); b = dv[idx].mean(1) * 100
            ds = 100 * (okc.mean(1) - okf.mean(1))
            fixed.append(dict(task=task, lang=l, tau=t, routed=r.mean(), saving=100 * (1 - r.mean()), full_acc=okf.mean(), cascade_acc=okc.mean(),
                              d=dv.mean() * 100, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), seeds_ok=int(((1 - r.mean()) >= 0.25) * (ds >= -3).sum()), n=len(ds)))
pd.DataFrame(rows).to_csv(OUT / 'cascade_tfidf_mbert_trainrule.csv', index=False)
pd.DataFrame(perseed).to_csv(OUT / 'cascade_tfidf_mbert_trainrule_per_seed.csv', index=False)
pd.DataFrame(fixed).to_csv(OUT / 'cascade_tfidf_mbert_fixed_tau.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(pd.DataFrame(fixed).round(3).to_string(index=False))

# ---- saving weighted by encoder FLOPs of each text (eq. 4), word count + 2 as a proxy for mBERT tokens ----
def flops(n): n = np.asarray(n, float); return 24 * n * 768**2 + 4 * n**2 * 768
def ntok_proxy(X): return np.minimum(np.array([len(re.findall(r'\w+|[^\w\s]', t)) + 2 for t in X]), 128)
lw = []
for task, DD, R in [('MASSIVE', DM, RM), ('Sentiment', DS, RS)]:
    for l in LANGS:
        trX, trY, vaX, vaY, teX, teY = DD[l]; w = flops(ntok_proxy(teX))
        v, C, vec, clf = tfidf_fit(trX, trY, vaX, vaY); ct = clf.predict_proba(vec.transform(teX)).max(1); conf, okk = oof_conf(trX, trY, C)
        sr, sf = [], []
        for s, ent in R[l].items():
            t = pick_tau(conf, okk, ent['S12']['configs']['S12']['val_acc']); r = ct < t; sr.append(1 - r.mean()); sf.append(1 - w[r].sum() / w.sum())
        lw.append(dict(task=task, lang=l, setting='rule', share=100 * np.mean(sr), flops_proxy=100 * np.mean(sf)))
        for t in [0.5, 0.7, 0.9]:
            r = ct < t; lw.append(dict(task=task, lang=l, setting=f'tau={t}', share=100 * (1 - r.mean()), flops_proxy=100 * (1 - w[r].sum() / w.sum())))
LW = pd.DataFrame(lw); LW['diff'] = LW.flops_proxy - LW.share; LW.to_csv(OUT / 'cascade_saving_length_weighted.csv', index=False)
print(LW.round(1).to_string(index=False)); print('max |diff|', round(LW['diff'].abs().max(), 2))
