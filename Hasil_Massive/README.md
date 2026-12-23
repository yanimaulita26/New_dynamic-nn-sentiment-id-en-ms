# Dynamic neural networks for multilingual sentiment classification (Indonesian, English, Malay)

Code, raw results and analysis for **Journal 1**: *Calibrated Early Exit in Dynamic Neural Networks for Multilingual Text Classification in Indonesian, English, and Malay* (Y. Maulita, A. Afnan, K. Muchtar, R. Roslidar). Part of a doctoral dissertation at Universitas Syiah Kuala.

> Status: manuscript in preparation. Add the citation and DOI here after publication.

> This repository holds the earlier verification study (experiments E1 and E1b: standard early exit, ACT, fixed shallower models, and the loss-weight ablation) and the exploratory sentiment study (E1c: TSC and APC-Exit on mBERT with CLS and mean pooling, DistilBERT, and IndoBERT), and the confirmatory test on MASSIVE scenario classification (mBERT, ten seeds), with the notebook `notebooks/Eksperimen_Utama_Disertasi_J1_SatuKaliJalan.ipynb` and raw results in `Hasil/` (files with `e1c` in their names) and, for MASSIVE, in `Hasil_Massive/`. The raw MASSIVE result file is compressed (`Hasil_Massive/results_e1c_mbert_massive.json.gz`; open it with `gzip.open` in Python). The pre-specification of the MASSIVE test is `PRAREGISTRASI_J1_KONFIRMATORI_MASSIVE.md` (Indonesian original, dated 24 November 2026, unchanged), with an English translation in `Hasil_Massive/PREREGISTRATION_J1_CONFIRMATORY_MASSIVE_EN.md`. It was not deposited in a public registry, and the commit date of these files postdates the experiments, so the order of specification and results rests on the authors' own record. Version 1 (five seeds) was superseded on the same day and is not included.

## What this repository contains

Multi-exit **multilingual BERT** (`bert-base-multilingual-cased`) for binary sentiment classification, trained jointly on Indonesian, English and Malay and evaluated per language. Compared methods:

- entropy-based and patience-based **early exit**,
- **Adaptive Computation Time (ACT)** with a differentiable ponder cost,
- **fixed shallower baselines** (first 4, 6, 8 layers) and the full 12-layer model.

Early exit and ACT **really truncate the computation** (layers after the exit are not executed). Predictions and layers used are checked against a full-computation simulation (agreement 100% in every timed configuration). Operating points are selected on validation data and judged on test data with paired bootstrap intervals (test items; seeds and items jointly), five seeds (42, 123, 2024, 7, 99).

## Layout

```
notebooks/
  Eksperimen_OpsiA_J1_DynamicNN.ipynb            E1: seeds 42, 123, 2024 (GPU)
  Eksperimen_E1b_Seed_Ablasi.ipynb               E1b: seeds 7, 99 + uniform exit-loss-weight ablation (continues E1)
  Eksperimen_Utama_Disertasi_J1_SatuKaliJalan.ipynb  E1c: TSC and APC-Exit, other backbones (GPU)
Src/
  core.py                    pure-numpy functions (FLOPs, entropy, exit rules, selection, summary)
  analyze_e1b.py             5-seed statistics and figures
  analyze_e1.py              same analysis for the first 3 seeds
  analyze_e1b_figuras_id.py  same statistics, Indonesian figure labels
  check_ponder_gradient.py   check that the ACT ponder cost reaches the halting units
  run_analysis.sh            regenerates stats_j1.json and the E1/E1b figures from the raw results
  review_analyses.py         exploratory analyses added after the confirmatory test: ablation of the components, dynamic exit vs. fixed head (MASSIVE), TF-IDF on MASSIVE
  cascade_analysis.py        exploratory TF-IDF to full-model cascade on both tasks (Table VIII of the paper)
Hasil/
  results_dynamic_A.json, latensi.csv, summary_dinamis.csv, ablasi_bobot.csv
                             E1/E1b raw results (5 seeds)
  *_3seed.*                  the first 3-seed run, kept unchanged for transparency
  stats_j1.json              every statistic of the earlier verification study
  fig1.png, fig2.png         E1/E1b figures with Indonesian labels (fig1_en.png, fig2_en.png: English labels)
  *_e1c_*                    E1c raw results, summaries, decisions, latency and Pareto plots per backbone
  master_*.csv               E1c decisions across backbones, sentiment only (updated copies with MASSIVE rows are in Hasil_Massive/)
Hasil_Massive/
  *_massive.*                confirmatory MASSIVE test (mBERT, 10 seeds): raw results (.json.gz), summaries, latency, head accuracy
  master_konfirmatori_massive*.csv  decisions on H1 to H4 and successes per seed and language
  master_*.csv               E1c decisions across backbones, sentiment and MASSIVE
  PREREGISTRATION_J1_CONFIRMATORY_MASSIVE_EN.md  English translation of the pre-specification
  review_*.csv               outputs of Src/review_analyses.py (exploratory)
  cascade_tfidf_mbert_*.csv  outputs of Src/cascade_analysis.py (exploratory; threshold rule, per seed, fixed thresholds)
Data/README.md               where the datasets come from (not redistributed)
audit_malay/                 human audit of 200 Malay sentiment labels (labels only, no texts)
PRAREGISTRASI_J1_KONFIRMATORI_MASSIVE.md   pre-specification of the MASSIVE test (Indonesian original)
requirements.txt
```

## Reproduce the numbers (no GPU needed)

```bash
pip install -r requirements.txt
sh Src/run_analysis.sh
```

The script is deterministic (fixed random generator). The output is identical to the committed `Hasil/stats_j1.json`.

The exploratory analyses added after the confirmatory test (Table IV and the MASSIVE rows of Table VII of the paper, and the fixed-head check on MASSIVE) are reproduced by `python3 Src/review_analyses.py amazon-massive-dataset-1.1.tar.gz` (needs scikit-learn; the archive is downloaded from the MASSIVE site). The cascade (Table VIII) is reproduced by `python3 Src/cascade_analysis.py amazon-massive-dataset-1.1.tar.gz`; it also downloads the sentiment data from GitHub, as the notebook does.

## Re-run the experiments (GPU needed)

1. Open `notebooks/Eksperimen_OpsiA_J1_DynamicNN.ipynb` in Google Colab with a T4 GPU and run it top to bottom. It downloads the datasets (see `Data/README.md`) and writes `results_dynamic_A.json`, `latensi.csv`, `summary_dinamis.csv`. Success criteria are fixed in the configuration cell before any result is seen; do not change them afterwards.
2. Run `notebooks/Eksperimen_E1b_Seed_Ablasi.ipynb` to add seeds 7 and 99 and the uniform-weight ablation.
3. Put the new files in `Hasil/` and run `Src/run_analysis.sh`.

Latency was measured at batch size 1 on an NVIDIA Tesla T4 (16 GB) in Google Colab, so absolute milliseconds depend on the hardware. Package versions are not pinned in this release; record `torch` and `transformers` versions when you re-run.

## Main results of the earlier verification study (five seeds, test sets)

| | Indonesian | English | Malay |
|---|---|---|---|
| Full model accuracy | 0.8961 | 0.9066 | 0.7956 |
| Early exit, entropy, θ = 0.3: computation saved | 46% | 47% | 41% |
| Accuracy change vs full model (points) | −0.13 | +0.46 | +0.24 |
| 95% lower bound, seeds and items (points) | −2.6 | −1.3 | −1.4 |
| Fixed 8 layers: computation saved | 33% | 33% | 33% |

Pre-specified criterion (no public registration): met for Malay and English, not for Indonesian (validation set of 76 texts is too coarse for the one-point tolerance). Early exit is not faster than the fixed 8-layer model in wall-clock time; ACT collapses to a near-constant depth in the tested configurations; patience-based exit collapses because the heads of layers 1–4 predict a single class.

## Licence

Code: MIT (see `LICENSE`). Datasets keep their own licences (see `Data/README.md`).

---

## Ringkasan (Bahasa Indonesia)

Repositori ini memuat studi awal Jurnal 1 (E1 dan E1b) dan studi eksplorasi sentimen (E1c: TSC dan APC-Exit, di `Hasil/`); hasil uji konfirmatori MASSIVE ada di folder `Hasil_Massive/`; dokumen pra-spesifikasinya ada di `PRAREGISTRASI_J1_KONFIRMATORI_MASSIVE.md` (terjemahan Inggris di `Hasil_Massive/PREREGISTRATION_J1_CONFIRMATORY_MASSIVE_EN.md`). Isinya kode eksperimen, hasil mentah, dan skrip analisis (keluar dini dan Adaptive Computation Time pada mBERT untuk klasifikasi sentimen bahasa Indonesia, Inggris, dan Melayu). Untuk mereproduksi seluruh angka dan gambar tanpa GPU, jalankan `pip install -r requirements.txt` lalu `sh Src/run_analysis.sh`. Untuk menjalankan ulang eksperimen, buka notebook di `notebooks/` di Google Colab (GPU T4) sesuai urutan di atas. Data tidak disertakan; lihat `Data/README.md`.
