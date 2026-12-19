# WESAD Multi-Seed LOSO Summary (Seeds 42–46, n = 15 subjects)

## Descriptives (mean over seeds 42–46 per subject; SD = sample SD, n-1)

  metric    model  n   mean  sd_population  sd_sample  ci95_low  ci95_high    min    max
accuracy      GRU 15 0.6238         0.1251     0.1295    0.5521     0.6955 0.4172 0.8517
accuracy LightGBM 15 0.6127         0.1646     0.1704    0.5183     0.7070 0.3266 0.8411
accuracy  XGBoost 15 0.6590         0.1309     0.1355    0.5839     0.7340 0.4141 0.8609
      f1      GRU 15 0.5059         0.1456     0.1507    0.4224     0.5894 0.2362 0.7861
      f1 LightGBM 15 0.4961         0.1602     0.1659    0.4043     0.5880 0.2059 0.7130
      f1  XGBoost 15 0.5206         0.1512     0.1565    0.4339     0.6072 0.1835 0.7451

## Paired comparisons (A - B, n = 15)

  metric         comparison  n_pairs  mean_diff  t_ci95_low  t_ci95_high  boot_ci95_low  boot_ci95_high  wilcoxon_p  cohen_dz  wilcoxon_p_holm
accuracy     GRU - LightGBM       15     0.0112     -0.0585       0.0808        -0.0461          0.0771      0.9780    0.0888           0.9780
accuracy      GRU - XGBoost       15    -0.0352     -0.1076       0.0373        -0.0985          0.0293      0.2524   -0.2688           0.6233
accuracy LightGBM - XGBoost       15    -0.0463     -0.1024       0.0097        -0.0985         -0.0006      0.2078   -0.4578           0.6233
      f1     GRU - LightGBM       15     0.0098     -0.0617       0.0812        -0.0518          0.0757      0.8469    0.0756           1.0000
      f1      GRU - XGBoost       15    -0.0147     -0.0883       0.0589        -0.0792          0.0509      0.9341   -0.1106           1.0000
      f1 LightGBM - XGBoost       15    -0.0244     -0.0658       0.0169        -0.0616          0.0125      0.2524   -0.3272           0.7571

## Seed stability (across seeds 42–46)

  metric    model  n_seeds  mean_over_seeds  sd_across_seeds  min_seed  max_seed                                              per_seed
accuracy      GRU        5           0.6238           0.0044    0.6176    0.6285 42:0.6176, 43:0.6243, 44:0.6271, 45:0.6215, 46:0.6285
accuracy LightGBM        5           0.6127           0.0000    0.6127    0.6127 42:0.6127, 43:0.6127, 44:0.6127, 45:0.6127, 46:0.6127
accuracy  XGBoost        5           0.6590           0.0000    0.6590    0.6590 42:0.6590, 43:0.6590, 44:0.6590, 45:0.6590, 46:0.6590
      f1      GRU        5           0.5059           0.0085    0.4952    0.5175 42:0.4952, 43:0.5033, 44:0.5105, 45:0.5029, 46:0.5175
      f1 LightGBM        5           0.4961           0.0000    0.4961    0.4961 42:0.4961, 43:0.4961, 44:0.4961, 45:0.4961, 46:0.4961
      f1  XGBoost        5           0.5206           0.0000    0.5206    0.5206 42:0.5206, 43:0.5206, 44:0.5206, 45:0.5206, 46:0.5206

## Timings

   model  seed  duration_s  mean_acc  mean_f1                             note
lightgbm    42       41.50  0.612650 0.496121 parity check: max|diff|=0.000000
 xgboost    42       59.30  0.658971 0.520569 parity check: max|diff|=0.000000
     gru    42      352.80  0.617623 0.495230 parity check: max|diff|=0.000000
lightgbm    43       44.45  0.612650 0.496121                               ok
 xgboost    43       58.79  0.658971 0.520569                               ok
     gru    43      357.93  0.624333 0.503267                               ok
lightgbm    44       37.86  0.612650 0.496121                               ok
 xgboost    44       58.31  0.658971 0.520569                               ok
     gru    44      352.70  0.627129 0.510470                               ok
lightgbm    45       44.15  0.612650 0.496121                               ok
 xgboost    45       60.11  0.658971 0.520569                               ok
     gru    45      353.42  0.621484 0.502887                               ok
lightgbm    46       36.45  0.612650 0.496121                               ok
 xgboost    46       58.94  0.658971 0.520569                               ok
     gru    46      355.59  0.628498 0.517531                               ok
