# Experiment 1: dataset validation (computed from raw files)

All checks passed: **True** (15/15)

## Checks

| check                                                                 | passed   | detail                                                                                                                                                       |
|:----------------------------------------------------------------------|:---------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| C-MAPSS train RUL ends at 0 for every engine                          | True     | 709/709 engines                                                                                                                                              |
| C-MAPSS RUL decreases by exactly 1 per cycle                          | True     | 1416/1416 units                                                                                                                                              |
| C-MAPSS test RUL at last cycle equals RUL_FD00x file (>0)             | True     | min 6, max 195                                                                                                                                               |
| C-MAPSS no missing values                                             | True     | 0 NaN                                                                                                                                                        |
| C-MAPSS cycles contiguous and increasing                              | True     | 1416/1416 units                                                                                                                                              |
| C-MAPSS unit ids unique across subsets/partitions                     | True     | each unit id belongs to one subset and partition                                                                                                             |
| IMS snapshots strictly chronological per bearing                      | True     | 12/12 bearings                                                                                                                                               |
| IMS failed bearings = 4 (T1_B3, T1_B4, T2_B1, T3_B3)                  | True     | IMS_T1_B3, IMS_T1_B4, IMS_T2_B1, IMS_T3_B3                                                                                                                   |
| IMS life fraction in [0,1] for failed bearings, NaN for censored      | True     | {'IMS_T1_B3': {'min': 0.0, 'max': 1.0}, 'IMS_T1_B4': {'min': 0.0, 'max': 1.0}, 'IMS_T2_B1': {'min': 0.0, 'max': 1.0}, 'IMS_T3_B3': {'min': 0.0, 'max': 1.0}} |
| IMS RUL never used (all NaN)                                          | True     | rul column is NaN; life fraction is the only regression label                                                                                                |
| IMS no missing features                                               | True     | 0 NaN                                                                                                                                                        |
| Naval is a full factorial grid (kMc x kMt x speed), not a time series | True     | 51 x 26 x 9 = 11934 vs 11934 rows                                                                                                                            |
| Naval kMc/kMt excluded from inputs                                    | True     | NAVAL_FEATURES has no kMc/kMt                                                                                                                                |
| Naval constant inputs identified                                      | True     | compressor_inlet_temp, compressor_inlet_pressure                                                                                                             |
| Naval no RUL label exists                                             | True     | condition estimation target (1-kMc)*100 only                                                                                                                 |

## Independent assets

| dataset   | domain       | partition        |   units |   rows |   op_conditions |   cycles_min |   cycles_median |   cycles_max |   failed_units |
|:----------|:-------------|:-----------------|--------:|-------:|----------------:|-------------:|----------------:|-------------:|---------------:|
| C-MAPSS   | cmapss_FD001 | test             |     100 |  13096 |               1 |           31 |           133.5 |          303 |              0 |
| C-MAPSS   | cmapss_FD001 | train            |     100 |  20631 |               1 |          128 |           199   |          362 |            100 |
| C-MAPSS   | cmapss_FD002 | test             |     259 |  33991 |               6 |           21 |           132   |          367 |              0 |
| C-MAPSS   | cmapss_FD002 | train            |     260 |  53759 |               6 |          128 |           199   |          378 |            260 |
| C-MAPSS   | cmapss_FD003 | test             |     100 |  16596 |               1 |           38 |           148   |          475 |              0 |
| C-MAPSS   | cmapss_FD003 | train            |     100 |  24720 |               1 |          145 |           220.5 |          525 |            100 |
| C-MAPSS   | cmapss_FD004 | test             |     248 |  41214 |               6 |           19 |           153.5 |          486 |              0 |
| C-MAPSS   | cmapss_FD004 | train            |     249 |  61249 |               6 |          128 |           234   |          543 |            249 |
| Naval     | naval        | all (kMc levels) |      51 |  11934 |               9 |          234 |           234   |          234 |              0 |

IMS bearings (one unit each):

| partition   |   rows |   failed_units |
|:------------|-------:|---------------:|
| IMS_T1_B1   |   2156 |              0 |
| IMS_T1_B2   |   2156 |              0 |
| IMS_T1_B3   |   2156 |              1 |
| IMS_T1_B4   |   2156 |              1 |
| IMS_T2_B1   |    984 |              1 |
| IMS_T2_B2   |    984 |              0 |
| IMS_T2_B3   |    984 |              0 |
| IMS_T2_B4   |    984 |              0 |
| IMS_T3_B1   |   6324 |              0 |
| IMS_T3_B2   |   6324 |              0 |
| IMS_T3_B3   |   6324 |              1 |
| IMS_T3_B4   |   6324 |              0 |

## C-MAPSS train vs official test distribution shift (Kolmogorov-Smirnov statistic, raw values)

Constant features per subset: cmapss_FD001: os3, s1, s18, s19; cmapss_FD003: os3, s18, s19

| domain       |   count |   mean |   max |
|:-------------|--------:|-------:|------:|
| cmapss_FD001 |      20 |  0.125 | 0.211 |
| cmapss_FD002 |      24 |  0.024 | 0.096 |
| cmapss_FD003 |      21 |  0.098 | 0.191 |
| cmapss_FD004 |      24 |  0.031 | 0.135 |

Test trajectories are truncated before failure, so a train/test shift towards healthy values is expected.

## C-MAPSS health-stage counts (rows)

|                           |     0 |     1 |    2 |
|:--------------------------|------:|------:|-----:|
| ('cmapss_FD001', 'test')  |  9902 |  2862 |  332 |
| ('cmapss_FD001', 'train') | 10531 |  7000 | 3100 |
| ('cmapss_FD002', 'test')  | 25160 |  7744 | 1087 |
| ('cmapss_FD002', 'train') | 27499 | 18200 | 8060 |
| ('cmapss_FD003', 'test')  | 13289 |  3016 |  291 |
| ('cmapss_FD003', 'train') | 14620 |  7000 | 3100 |
| ('cmapss_FD004', 'test')  | 33484 |  6866 |  864 |
| ('cmapss_FD004', 'train') | 36100 | 17430 | 7719 |

## IMS health stages per bearing (rows; onset rule from the first 10 % of each run)

| unit      |    0 |    1 |   2 |
|:----------|-----:|-----:|----:|
| IMS_T1_B1 | 2156 |    0 |   0 |
| IMS_T1_B2 | 2120 |   36 |   0 |
| IMS_T1_B3 | 2009 |    0 | 147 |
| IMS_T1_B4 | 1667 |  144 | 345 |
| IMS_T2_B1 |  532 |  353 |  99 |
| IMS_T2_B2 |  822 |  162 |   0 |
| IMS_T2_B3 |  892 |   92 |   0 |
| IMS_T2_B4 |  660 |  324 |   0 |
| IMS_T3_B1 | 6172 |  152 |   0 |
| IMS_T3_B2 | 6161 |  163 |   0 |
| IMS_T3_B3 | 5940 |    0 | 384 |
| IMS_T3_B4 | 2330 | 3994 |   0 |

Censored bearings that show 'degraded' snapshots indicate the onset rule is sensitive to baseline noise; IMS health stages are therefore reported but not used as a headline metric.

## IMS largest sampling gap relative to the median gap

| unit      |   max_gap/median |
|:----------|-----------------:|
| IMS_T1_B1 |                1 |
| IMS_T1_B2 |                1 |
| IMS_T1_B3 |                1 |
| IMS_T1_B4 |                1 |
| IMS_T2_B1 |                1 |
| IMS_T2_B2 |                1 |
| IMS_T2_B3 |                1 |
| IMS_T2_B4 |                1 |
| IMS_T3_B1 |                1 |
| IMS_T3_B2 |                1 |
| IMS_T3_B3 |                1 |
| IMS_T3_B4 |                1 |
