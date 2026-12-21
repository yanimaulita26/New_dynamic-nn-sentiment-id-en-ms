# Pre-specification (version 2): confirmatory test of operating point reliability (TSC) on MASSIVE

> **English translation, made on 21 December 2026 for reviewers.** The binding document is the Indonesian original, `PRAREGISTRASI_J1_KONFIRMATORI_MASSIVE.md`, kept unchanged in this repository. Where the two differ, the original holds.

**Fixed:** 24 November 2026, BEFORE any training or analysis on MASSIVE data.
**Revision history:** version 1 (5 seeds) was written first on the same day. The power analysis (Section 6) showed that 5 seeds were not enough, so version 2 raised the number of seeds to 10 and the safeguard to 8 of 10 seeds. The change was made BEFORE any MASSIVE data were trained on or seen. If version 1 has been saved or committed, save version 2 as a dated revision; do not delete version 1.
**Authors:** Yani Maulita (researcher), with the help of Claude (analysis and implementation).
**Project:** dissertation "Multilingual Text Classification Using Dynamic Neural Networks (A Study on Indonesian, English, and Malay Data)", Journal 1.

## 1. Status of the evidence (stated honestly)
- The hypotheses below **come from the sentiment data (Tiers 1 to 3, seen on 24 November 2026)**. On those data they are **exploratory**: on mBERT sentiment, standard early exit (EE) saved 10.8% on Indonesian on average, with a standard deviation of 24.2 points across seeds, and only 1 of 5 seeds reached a 25% saving, whereas TSC (EE2c) saved 39.5% with a standard deviation of 7.1 points, in 5 of 5 seeds. The decision rule fixed in advance for sentiment (TSC or APC-Exit beats EE by at least 5 FLOPs points in Malay and in Indonesian or English) was **not met** for mBERT CLS.
- MASSIVE had not been trained on or analysed by the researcher or by Claude. This test is the **first confirmatory test** of the reliability hypothesis.

## 2. Design (must not be changed after the data are seen)
- Data: MASSIVE 1.1, scenario classification (18 classes), id-ID, en-US, ms-MY. Training: 3,000 utterances per language (the same ids across languages, seed 42). **Validation reduced** to 76 (ID), 76 (EN), and 294 (MS) utterances, following the sentiment validation sizes, so that the condition under test (small validation) is the same. Test: the full official split (2,974 per language).
- Model: mBERT, CLS pooling. Seeds: 42, 123, 2024, 7, 99, 2025, 31, 64, 128, 256 (ten; none added and none removed). All hyperparameters, thresholds, and criteria are the same as for Tier 1 sentiment (selection tolerance of 1 point on validation; FLOPs saving of at least 25%; non-inferiority with the lower bound of the 95% CI at least -3 points).
- Families: **BASE** = EE-entropy (standard early exit), **TSC** = EE2c-entropy (two stages + temperature calibration), **APC** = EEqc-entropy (APC-Exit + temperature calibration). Only the entropy variants are used for H1.
- **Success** for (seed s, language L, family F): at the operating point selected on validation for F in seed s, (a) FLOPs saving >= 25% AND (b) test accuracy difference to the full model of the same seed >= -3.0 points.

## 3. Hypotheses
**H1 (primary; the only test given alpha 0.05).** TSC is more reliable than BASE. Unit: (seed, language) pair, 30 pairs. Let a = the number of pairs in which TSC succeeds and BASE fails, and b = the reverse. Statistic: exact one-sided sign test, p = P(Binomial(a+b, 0.5) >= a). **H1 is supported if p < 0.05 AND, in at least 8 of 10 seeds, the number of TSC successes (over the three languages) >= the number of BASE successes.** The pairs are not fully independent (one joint model per seed; the languages are parallel translations), so p is indicative; the seed-level condition is added as a safeguard. If BASE succeeds in all 30 pairs, H1 cannot be supported (ceiling effect), and this is reported.

**H2 (secondary; no significance claim).** Accuracy is not sacrificed: TSC meets the E1 criterion (mean saving >= 25% and lower bound of the 95% CI >= -3 points) in Malay and in Indonesian or English.

**H3 (secondary).** The architecture adds to TSC: APC meets the E1 criterion and saves at least 5 points more than TSC, in Malay and in Indonesian or English.

**H4 (secondary; the original main claim, which failed on sentiment).** TSC and APC each save at least 5 points more than BASE while meeting the E1 criterion, in Malay and in Indonesian or English.

Descriptive, without claims: success rates, mean and standard deviation of saving per family and language, and the patience variants.

## 4. Rules of interpretation
- **H1 supported:** it may be written that TSC improves the reliability of operating point selection with a small validation set, confirmed on a second task. Other claims (larger savings than EE, benefit of the architecture) may be written only if H3 or H4 is met.
- **H1 not supported:** the reliability finding on sentiment is reported as exploratory and not replicated, and is not presented as a contribution.
- Configurations or seeds that fail are reported; no seed is dropped or added. A configuration is repeated only for a technical error recorded in `master_log.txt`.
- No change to hyperparameters, criteria, validation size, or the definition of success after the data are seen. Additional analyses may be done but must be labelled exploratory.

## 5. Known limitations
- MASSIVE is parallel data: the Indonesian and Malay texts are translations of the same source texts, so the three languages are not independent evidence.
- The task differs from sentiment (18 classes, virtual assistant utterances). The reduced validation set is artificial and was chosen to mimic the sentiment condition.
- Ten seeds give adequate power only if the effect is as large as on sentiment (see Section 6); a non-significant result does not mean there is no effect.
- This test does not test latency.

## 6. Power analysis (done before the MASSIVE data; Monte Carlo simulation, 20,000 repetitions, pairs treated as independent)
Probability that H1 is supported when the true success probability per pair is (BASE, TSC). On sentiment, about (0.67, 1.00) was observed.

| Seeds | BASE 0.67 / TSC 1.00 | 0.67 / 0.95 | 0.67 / 0.90 | 0.50 / 0.90 | no effect (0.67 / 0.67) |
|---|---|---|---|---|---|
| 5 | 0.58 | 0.38 | 0.24 | 0.64 | 0.02 |
| 8 | 0.94 | 0.70 | 0.46 | 0.88 | 0.03 |
| **10 (used)** | **0.99** | **0.82** | **0.59** | **0.95** | **0.03** |

Meaning: if the effect on MASSIVE is as strong as on sentiment, this test is almost certain to detect it; if the effect is half as large, the chance is about 6 in 10; if there is no effect, the chance of a false positive is about 3%. A negative result for a small effect does not prove that there is no effect.
