# Revision runs for the TR peer review: results (2026-12-16)

**Run.** Kaggle notebook `notebook80ab10bc7e`, Version 1, GPU T4 x2.
- Committed about 09:56 UTC; ran for about 3.4 h.
- 330 of 330 new runs finished, 0 failed. 540 earlier runs were reused for the paired contrasts.
- pytest: 25 passed, 1 skipped, 1 failed. The failure is `test_dashboard_has_no_hardcoded_metrics`, which needs `app.py`. That file is not part of the Kaggle copy, so the failure has nothing to do with these runs.

**Data source.** The six tables in `tables/` were transcribed from the Kaggle log page. For each one, the SHA-256 of the transcribed CSV matches the hash computed in the browser from the log rows (all six match). The full zip (`revision_results.zip`, 394 MB) is in the notebook Output tab.

**Provenance.** Code C (controlled run). All runs use 5 seeds and unit-level splits.

**How to read the statistics.**
- ΔRMSE is in cycles.
- "hier CI90" is the 90% interval from a seed×engine hierarchical bootstrap.
- TOST margin is ±2 cycles.
- Holm-adjusted bootstrap p-values are in the CSVs.
- "near-EOL" means test windows with true RUL ≤ 30.

## R2-01: Do the baselines benefit from target statistics?

The new "source" arm fits the scaler on source training units only, with one global statistic set. The old arm fit per-domain statistics on the source plus the unlabelled target; in the cross-condition settings it also used per-operating-condition statistics.

| Setting | GRU-MT: source / target stats | DANN: source / target stats | DANN − GRU-MT (source-only), hier CI90 |
|---|---|---|---|
| FD001→FD003 | 22.48 / 21.30 | 18.16 / 21.47 | −4.32 [−9.44, 1.17], inconclusive |
| FD003→FD001 | 14.38 / 21.24 | 14.27 / 18.79 | −0.10 [−1.58, 1.15], **equivalent** |
| FD001→FD002 | 36.47 / 17.52 | 31.92 / 18.28 | −4.56 [−10.69, 12.99], inconclusive |
| FD003→FD004 | 55.86 / 20.33 | 31.66 / 20.87 | **−24.20 [−28.89, −18.71], DANN better beyond margin** |

RMSE values are seed-ensemble RMSE (`R1_srcnorm_models.csv`).

**Same operating condition (FD001↔FD003).** Target statistics did **not** inflate the reported results.
- With source-only statistics, the deep models are as good or better.
- FD003→FD001: every deep model improves by 4.5 to 7.4 cycles, beyond the margin.
- FD001→FD003: GRU improves by 7.0 cycles.
- So the reviewer's leakage concern does not change these numbers in the paper's favour. The Table VI footnote is still factually wrong and must be corrected.

**Cross-condition (FD001→FD002, FD003→FD004).**
- Every deep model loses 11 to 36 cycles without target per-condition statistics (all beyond the margin).
- The per-condition normalisation fitted on unlabelled target data is therefore itself an unsupervised adaptation step, and it is the main reason these transfers work.
- When it is removed, DANN is clearly better than GRU-MT on FD003→FD004 (−24.2 cycles).
- The paper must present the normalisation as an adaptation method, not a neutral preprocessing step.
- Defensible claim: "DANN's advantage appears only when target-condition normalisation is withheld; with it, DANN adds nothing."
- Caveat: this arm changes two things at once, the source of the statistics and per-condition versus global scaling. FD001 and FD003 have one operating condition, so source-only per-condition statistics cannot exist for the target's unseen conditions.

**Ridge without target statistics extrapolates badly** (RMSE 77–78 on FD001→FD003 and FD001→FD002). Report this, but don't use ridge as the "classical" reference in source-only settings.

## R2-02: One-factor ablation (what causes the near-EOL over-prediction?)

These are the within-C-MAPSS results (`R2_ablation_controls.csv`). Each step changes one factor. The values are hier CI90 on the RUL ≤ 30 windows.

| Step | ΔRMSE near-EOL | Bias change | Verdict |
|---|---|---|---|
| Multitask network architecture (GRU-MT without health loss − GRU) | **+3.79 [1.79, 5.60]** | +5.10 | worse; not shown beyond the margin |
| Health-stage loss (GRU-MT − same network without health loss) | +0.14 [−1.49, 1.76] | −0.73 | **equivalent** |
| DANN sampler + target windows (DANN-λ0 − GRU-MT-bal) | +2.11 [0.35, 3.82] | +2.03 | worse; not shown beyond the margin |
| Domain head without reversal | −0.04 [−0.44, 0.46] | −0.12 | equivalent |
| Gradient reversal (DANN − DANN-λ0) | +0.50 [−0.99, 2.11] | +0.62 | inconclusive |

- Within C-MAPSS, near-EOL over-prediction comes from the **multitask network architecture** (+3.8) and the **domain-balanced sampler with target windows** (+2.1). It does not come from the health-stage loss or from gradient reversal.
- The manuscript's "multitask design causes the bias" must be narrowed to the architecture. A "health-label supervision" reading is not supported.
- Over all test windows, the multitask network without health loss (gru_mt_noh) has the lowest RMSE of any model (13.71 against 14.33 for GRU-MT; ensemble).
- **The pattern is setting-dependent.** In FD001→FD003, near-EOL:
  - health loss −12.5 (helps, beyond margin)
  - sampler +11.8 (hurts, beyond margin)
  - gradient reversal −18.1 (helps, beyond margin)
- So the within-domain decomposition must not be generalised to the transfers.

## R2-08: Four more transfer pairs (per-condition normalisation, as the main protocol)

| Pair | DANN − GRU-MT (all windows) | CORAL − GRU-MT | Note |
|---|---|---|---|
| FD002→FD001 | −0.57 [−2.16, 0.88], inconclusive | −0.45, **equivalent** | GRU/LSTM (14.0) beat every multitask/DA model (~17); DANN − GRU +2.9 |
| FD004→FD003 | +0.32 [−0.85, 1.56], **equivalent** | +0.81, equivalent | DANN beats ridge by 5.5 (beyond margin) |
| FD002→FD004 | +3.25 [1.16, 5.87], DANN worse | +1.24, inconclusive | near-EOL: DANN − GRU-MT +9.9, beyond margin |
| FD004→FD002 | 0.00 [−1.00, 1.06], **equivalent** | +0.15, equivalent | |

- In none of the four new pairs is DANN or CORAL better than the no-adaptation multitask GRU.
- DANN is equivalent in 2 pairs, inconclusive in 1 and worse in 1. CORAL is equivalent in 3 pairs and inconclusive in 1.
- This extends the paper's main finding, "domain adaptation adds nothing over a matched multitask baseline", from 4 to 8 C-MAPSS transfer settings.

## What changes in the manuscript (not edited yet)

1. Rewrite the Table VI footnote. Describe per-condition target normalisation as an unsupervised adaptation step. Add the source-only arm as a table, either in the main text or in the supplement.
2. Narrow the near-EOL claim to "the multitask network architecture and the domain-balanced sampler", using the one-factor table. State that this is a within-domain result and that it reverses in FD001→FD003.
3. Add the four new pairs to the transfer table, with a sentence saying no pair favours DA.
4. Add the source-only result: "DANN helps only when target-condition statistics are withheld (FD003→FD004 −24.2)". This is a new, defensible contribution.
5. The FD003→FD001 wording from R2-03 is still needed: the upper bound of the 90% CI is −1.66, inside the margin.
