# Audit of the Malay sentiment labels

A random sample of 200 texts from the Malay corpus (125 positive and 75 negative by the corpus labels) was labelled by a human annotator fluent in Malay, who did not see the corpus labels (pass 1). The 46 texts on which pass 1 disagreed with the corpus were labelled again blind (pass 2). Only one annotator was available.

Files
- `audit_malay_200_labels.csv`: `no`, `id` (row id in the Malay corpus), `label_corpus`, `label_pass1`, `label_pass2_disagreements_only` (empty for the 154 texts not re-examined). The texts themselves are not redistributed; see `Data/README.md`.
- `agreement.py`: recomputes the figures below (`python3 agreement.py audit_malay_200_labels.csv`).

Results
- Pass 1: agreement with the corpus 154/200 = 77.0% (95% Wilson 70.7 to 82.3%), Cohen's kappa 0.52.
- Pass 2: agreed with the corpus on 30 of the 46 disagreements, leaving 16 texts (8%) disputed in both passes.
- Combined: 92.0%, kappa 0.83. This is an upper bound, because only the disagreements were re-examined.
