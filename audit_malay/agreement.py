"""Agreement between a human Malay annotator and the corpus labels (200 sampled texts).
Usage: python3 agreement.py audit_malay_200_labels.csv"""
import sys, pandas as pd
from scipy.stats import binomtest
d = pd.read_csv(sys.argv[1])
def kappa(a, b):
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in ("positive", "negative"))
    return po, (po - pe) / (1 - pe)
s = int((d.label_pass1 == d.label_corpus).sum()); n = len(d)
po, k = kappa(d.label_pass1, d.label_corpus); ci = binomtest(s, n).proportion_ci(method="wilson")
print(f"Pass 1 (blind, all {n}): agree {s}/{n} = {100*po:.1f}% [95% Wilson {100*ci.low:.1f}, {100*ci.high:.1f}], Cohen kappa {k:.3f}")
r = d.dropna(subset=["label_pass2_disagreements_only"])
print(f"Pass 2 (blind, only the {len(r)} pass-1 disagreements): agrees with corpus on {(r.label_pass2_disagreements_only == r.label_corpus).sum()}, same as pass 1 on {(r.label_pass2_disagreements_only == r.label_pass1).sum()}")
f = d.label_pass2_disagreements_only.fillna(d.label_pass1)
po2, k2 = kappa(f, d.label_corpus)
print(f"Combined (upper bound, only disagreements re-examined): {100*po2:.1f}%, kappa {k2:.3f}")
