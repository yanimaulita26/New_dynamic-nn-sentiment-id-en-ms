"""Exploratory analyses added during revision of Journal 1 (no GPU needed).

1. Ablation of the components (sentiment and MASSIVE): saving, accuracy difference and
   seeds meeting the criterion at the validation-selected operating point.
2. MASSIVE: dynamic exit against always stopping at a fixed exit head of the same network
   at the same average depth (linear interpolation between neighbouring layers).
3. MASSIVE: TF-IDF + logistic regression per language, compared with the neural systems
   by a paired bootstrap over test items.

The selection and summary functions are the notebook's own (read from the compressed
source inside notebooks/Eksperimen_Utama_Disertasi_J1_SatuKaliJalan.ipynb).

Usage, from the repository root:
    python3 Src/review_analyses.py path/to/amazon-massive-dataset-1.1.tar.gz
The MASSIVE archive is at
https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz
Outputs are written to Hasil_Massive/review_*.csv.
"""
import base64, gzip, json, re, sys, tarfile, time, zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'Hasil_Massive'
NB = ROOT / 'notebooks' / 'Eksperimen_Utama_Disertasi_J1_SatuKaliJalan.ipynb'

# ---- the notebook's own pure functions (select_point, make_summary, ...) ----
cell = ''.join(json.load(open(NB, encoding='utf8'))['cells'][8]['source'])
SRC = json.loads(zlib.decompress(base64.b64decode(re.search(r'b64decode\("([^"]+)"\)', cell).group(1))))
G = {'REF': 'S12', 'K_BASE': 12, 'np': np, 'pd': pd}
exec(SRC['pure'], G)
select_point, make_summary = G['select_point'], G['make_summary']

RS = json.load(open(ROOT / 'Hasil' / 'results_e1c_mbert.json'))
RM = json.load(gzip.open(OUT / 'results_e1c_mbert_massive.json.gz'))
LANGS = ['ID', 'EN', 'MS']

# ---- 1. ablation ----
FAMS = [('EE-entropi', 'Joint heads (EE)'), ('EEc-entropi', 'Joint + calibration'), ('EE2-entropi', 'Two stage'),
        ('EE2c-entropi', 'Two stage + calibration (TSC)'), ('EEk-entropi', 'Two stage + self-distillation'),
        ('EEkc-entropi', 'Two stage + self-distillation + calibration'), ('EEp-entropi', 'APC head, no carry'),
        ('EEpc-entropi', 'APC head, no carry + calibration'), ('EEq-entropi', 'APC-Exit'), ('EEqc-entropi', 'APC-Exit + TSC')]
rows = []
for task, res in [('Sentiment', RS), ('MASSIVE', RM)]:
    S = make_summary(res, 1.0, 0.25, 3.0)
    for fam, label in FAMS:
        for lang in LANGS:
            k = n = 0
            for s, ent in res[lang].items():
                _, c = select_point(ent, fam, 1.0, 'S12'); ref = ent['S12']['configs']['S12']
                n += 1; k += (1 - c['rel_flops'] >= 0.25) and ((c['acc'] - ref['acc']) * 100 >= -3.0)
            r = S[(S.bahasa == lang) & (S.keluarga == fam)].iloc[0]
            rows.append(dict(task=task, variant=label, family=fam, lang=lang, saving_pct=100 * r.hemat_FLOPs_rata2,
                             d_pts=r.selisih_akurasi_pts, ci_lo=r.CI95_bawah, ci_hi=r.CI95_atas, seeds_ok=k, n_seeds=n))
pd.DataFrame(rows).to_csv(OUT / 'review_ablation_components.csv', index=False)

# ---- 2. dynamic exit against a fixed head at the same depth (MASSIVE) ----
KEY = {'EE-entropi': ('EE', 'EE'), 'EE2c-entropi': ('EE2', 'TSC'), 'EEqc-entropi': ('EEQ', 'APC-Exit+TSC')}
rows = []
for fam, (key, name) in KEY.items():
    for lang in LANGS:
        for s, ent in RM[lang].items():
            cn, c = select_point(ent, fam, 1.0, 'S12')
            if cn == 'S12':
                rows.append(dict(method=name, lang=lang, seed=s, depth=12.0, diff=0.0)); continue
            own = float(np.interp(c['layers'], np.arange(1, 13), ent[key]['diag']['acc_per_layer']))
            best = max(float(np.interp(c['layers'], np.arange(1, 13), ent[k]['diag']['acc_per_layer'])) for k in ['EE', 'EE2', 'EEkd', 'EEP', 'EEQ'])
            rows.append(dict(method=name, lang=lang, seed=s, depth=c['layers'], diff=100 * (c['acc'] - own), diff_best_fixed=100 * (c['acc'] - best)))
F = pd.DataFrame(rows); F.to_csv(OUT / 'review_dynamic_vs_fixed_head_per_seed.csv', index=False)
F.groupby(['method', 'lang'], sort=False).agg(depth=('depth', 'mean'), diff=('diff', 'mean'), sd=('diff', 'std'),
    seeds_positive=('diff', lambda x: int((x > 0).sum())), diff_best_fixed=('diff_best_fixed', 'mean')).reset_index().to_csv(
    OUT / 'review_dynamic_vs_fixed_head.csv', index=False)

# ---- 3. TF-IDF on MASSIVE (same split as the notebook's data cell) ----
LOC = {'ID': 'id-ID', 'EN': 'en-US', 'MS': 'ms-MY'}; raw = {}
with tarfile.open(sys.argv[1]) as tf:
    for lang, loc in LOC.items():
        m = next(x for x in tf.getmembers() if x.name.endswith('/' + loc + '.jsonl'))
        raw[lang] = pd.DataFrame([json.loads(l) for l in tf.extractfile(m).read().decode('utf-8').splitlines()])[['id', 'partition', 'scenario', 'utt']]
        raw[lang]['id'] = raw[lang]['id'].astype(str)
SC = {s: i for i, s in enumerate(sorted(raw['EN']['scenario'].unique()))}
ids_tr = sorted(raw['EN'].loc[raw['EN'].partition == 'train', 'id'])
keep = set(np.random.default_rng(42).choice(ids_tr, 3000, replace=False).tolist())
VALN = {'ID': 76, 'EN': 76, 'MS': 294}
CGRID = [0.1, 0.3, 1, 3, 10, 30, 100]
rng = np.random.default_rng(0); rows = []; sel = []
for lang, d in raw.items():
    tr = d[(d.partition == 'train') & d.id.isin(keep)]; va = d[d.partition == 'dev']; te = d[d.partition == 'test']
    order = sorted(va.id.tolist()); order = [order[i] for i in np.random.default_rng(123).permutation(len(order))]
    va = va[va.id.isin(set(order[:VALN[lang]]))]
    y = np.array(te.scenario.map(SC)); assert y.tolist() == RM['_meta'][lang]['y'], 'test order differs from the neural results'
    best = None
    for C in CGRID:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = vec.fit_transform(tr.utt)
        clf = LogisticRegression(C=C, max_iter=5000, random_state=0).fit(X, tr.scenario.map(SC))
        v = float((clf.predict(vec.transform(va.utt)) == va.scenario.map(SC).values).mean())
        if best is None or v > best[0]: best = (v, C, vec, clf)
    v, C, vec, clf = best; pred = clf.predict(vec.transform(te.utt)); ok_tf = (pred == y).astype(float)
    t0 = time.perf_counter()
    for t in te.utt.tolist()[:200]: clf.predict(vec.transform([t]))
    sel.append(dict(lang=lang, C=C, val_acc=v, test_acc=ok_tf.mean(), cpu_ms_per_text=1000 * (time.perf_counter() - t0) / 200))
    idx = rng.integers(0, len(y), size=(2000, len(y)))
    for name, fam in [('Full model', None), ('EE', 'EE-entropi'), ('TSC', 'EE2c-entropi'), ('APC-Exit+TSC', 'EEqc-entropi')]:
        ok = [(np.array((ent['S12']['configs']['S12'] if fam is None else select_point(ent, fam, 1.0, 'S12')[1])['preds']) == y).astype(float)
              for ent in RM[lang].values()]
        dv = ok_tf - np.mean(ok, axis=0); b = dv[idx].mean(1) * 100
        rows.append(dict(lang=lang, system=name, tfidf_acc=ok_tf.mean(), system_acc=float(np.mean([o.mean() for o in ok])),
                         d=dv.mean() * 100, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
pd.DataFrame(sel).to_csv(OUT / 'review_tfidf_selection.csv', index=False)
pd.DataFrame(rows).to_csv(OUT / 'review_tfidf_vs_neural.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
