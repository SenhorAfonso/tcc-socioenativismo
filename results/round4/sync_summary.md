# Synchronized DREAMER EEG+ECG experiment
Seeds per arm: {'ecg_masked': 5, 'eeg_masked': 5, 'eeg_orig': 5, 'eeg_unmasked': 5, 'fusion_masked': 5, 'mean_baseline': 5}

## Descriptives (mean over seeds per subject; SD = sample SD, n-1)

       metric         model  n   mean  sd_population  sd_sample  ci95_low  ci95_high    min    max
  MAE_Valence mean_baseline 23  1.115          0.163      0.167     1.043      1.187  0.754  1.389
  MAE_Valence      eeg_orig 23  1.173          0.153      0.157     1.105      1.240  0.874  1.501
  MAE_Valence  eeg_unmasked 23  1.144          0.142      0.145     1.081      1.207  0.898  1.423
  MAE_Valence    eeg_masked 23  1.127          0.159      0.162     1.056      1.197  0.842  1.453
  MAE_Valence    ecg_masked 23  1.183          0.149      0.153     1.117      1.249  0.893  1.497
  MAE_Valence fusion_masked 23  1.161          0.149      0.152     1.096      1.227  0.914  1.509
  MAE_Arousal mean_baseline 23  0.914          0.161      0.164     0.843      0.985  0.634  1.276
  MAE_Arousal      eeg_orig 23  0.927          0.161      0.165     0.856      0.999  0.680  1.329
  MAE_Arousal  eeg_unmasked 23  0.939          0.182      0.186     0.859      1.020  0.618  1.353
  MAE_Arousal    eeg_masked 23  0.984          0.206      0.211     0.893      1.075  0.632  1.426
  MAE_Arousal    ecg_masked 23  0.964          0.163      0.167     0.892      1.037  0.580  1.186
  MAE_Arousal fusion_masked 23  1.008          0.184      0.188     0.927      1.089  0.645  1.315
MAE_Dominance mean_baseline 23  0.919          0.182      0.187     0.839      1.000  0.584  1.366
MAE_Dominance      eeg_orig 23  0.919          0.205      0.210     0.828      1.010  0.534  1.529
MAE_Dominance  eeg_unmasked 23  0.921          0.206      0.210     0.830      1.012  0.548  1.549
MAE_Dominance    eeg_masked 23  0.980          0.214      0.219     0.885      1.074  0.626  1.611
MAE_Dominance    ecg_masked 23  0.972          0.201      0.205     0.883      1.061  0.598  1.384
MAE_Dominance fusion_masked 23  1.014          0.195      0.199     0.928      1.100  0.677  1.472
   R2_Valence mean_baseline 23 -0.061          0.051      0.052    -0.084     -0.039 -0.208 -0.002
   R2_Valence      eeg_orig 23 -0.152          0.104      0.106    -0.198     -0.107 -0.455 -0.022
   R2_Valence  eeg_unmasked 23 -0.128          0.121      0.124    -0.181     -0.074 -0.341  0.029
   R2_Valence    eeg_masked 23 -0.101          0.122      0.125    -0.155     -0.047 -0.357  0.117
   R2_Valence    ecg_masked 23 -0.163          0.119      0.122    -0.216     -0.110 -0.385  0.027
   R2_Valence fusion_masked 23 -0.162          0.147      0.150    -0.227     -0.097 -0.434  0.092
   R2_Arousal mean_baseline 23 -0.154          0.227      0.232    -0.254     -0.054 -0.875 -0.000
   R2_Arousal      eeg_orig 23 -0.275          0.394      0.402    -0.449     -0.101 -1.624  0.039
   R2_Arousal  eeg_unmasked 23 -0.266          0.394      0.403    -0.440     -0.092 -1.407  0.068
   R2_Arousal    eeg_masked 23 -0.384          0.419      0.428    -0.569     -0.199 -1.662 -0.010
   R2_Arousal    ecg_masked 23 -0.356          0.445      0.455    -0.553     -0.159 -1.683  0.178
   R2_Arousal fusion_masked 23 -0.500          0.588      0.601    -0.760     -0.240 -2.777 -0.001
 R2_Dominance mean_baseline 23 -0.164          0.240      0.245    -0.270     -0.058 -1.021 -0.000
 R2_Dominance      eeg_orig 23 -0.299          0.501      0.512    -0.520     -0.078 -2.115  0.099
 R2_Dominance  eeg_unmasked 23 -0.294          0.446      0.456    -0.491     -0.097 -1.750  0.109
 R2_Dominance    eeg_masked 23 -0.450          0.410      0.419    -0.631     -0.269 -1.662 -0.013
 R2_Dominance    ecg_masked 23 -0.446          0.639      0.653    -0.729     -0.164 -2.926  0.041
 R2_Dominance fusion_masked 23 -0.559          0.431      0.441    -0.750     -0.369 -1.694  0.045

## Paired comparisons (A - B)

       metric                    comparison  n_pairs  mean_diff  t_ci95_low  t_ci95_high  boot_ci95_low  boot_ci95_high  wilcoxon_p  cohen_dz                                 family  wilcoxon_p_holm
  MAE_Valence    fusion_masked - eeg_masked       23     0.0348      0.0086       0.0610         0.0104          0.0590      0.0075    0.5735                fusion benefit over EEG           0.0224
  MAE_Arousal    fusion_masked - eeg_masked       23     0.0244     -0.0101       0.0588        -0.0079          0.0573      0.1262    0.3054                fusion benefit over EEG           0.1262
MAE_Dominance    fusion_masked - eeg_masked       23     0.0342      0.0043       0.0641         0.0070          0.0633      0.0101    0.4952                fusion benefit over EEG           0.0224
  MAE_Valence    fusion_masked - ecg_masked       23    -0.0212     -0.0493       0.0069        -0.0482          0.0042      0.2595   -0.3265                fusion benefit over ECG           0.2595
  MAE_Arousal    fusion_masked - ecg_masked       23     0.0437      0.0058       0.0816         0.0096          0.0794      0.0749    0.4989                fusion benefit over ECG           0.1567
MAE_Dominance    fusion_masked - ecg_masked       23     0.0421     -0.0018       0.0861         0.0013          0.0827      0.0522    0.4149                fusion benefit over ECG           0.1567
  MAE_Valence     eeg_masked - eeg_unmasked       23    -0.0177     -0.0382       0.0029        -0.0366          0.0011      0.0918   -0.3721 length-aware vs unmasked pooling (EEG)           0.0918
  MAE_Arousal     eeg_masked - eeg_unmasked       23     0.0446      0.0114       0.0778         0.0168          0.0779      0.0054    0.5810 length-aware vs unmasked pooling (EEG)           0.0108
MAE_Dominance     eeg_masked - eeg_unmasked       23     0.0592      0.0307       0.0877         0.0336          0.0857      0.0003    0.8988 length-aware vs unmasked pooling (EEG)           0.0009
  MAE_Valence       eeg_unmasked - eeg_orig       23    -0.0283     -0.0516      -0.0049        -0.0508         -0.0076      0.0214   -0.5238         scaling effect (EEG, unmasked)           0.0641
  MAE_Arousal       eeg_unmasked - eeg_orig       23     0.0117     -0.0142       0.0376        -0.0137          0.0346      0.2595    0.1953         scaling effect (EEG, unmasked)           0.5189
MAE_Dominance       eeg_unmasked - eeg_orig       23     0.0014     -0.0333       0.0361        -0.0317          0.0330      0.8229    0.0171         scaling effect (EEG, unmasked)           0.8229
  MAE_Valence    eeg_masked - mean_baseline       23     0.0113     -0.0312       0.0538        -0.0286          0.0510      0.7314    0.1151          EEG vs training-mean baseline           0.7314
  MAE_Arousal    eeg_masked - mean_baseline       23     0.0694      0.0229       0.1158         0.0273          0.1138      0.0149    0.6452          EEG vs training-mean baseline           0.0303
MAE_Dominance    eeg_masked - mean_baseline       23     0.0603      0.0198       0.1007         0.0238          0.0987      0.0101    0.6439          EEG vs training-mean baseline           0.0303
  MAE_Valence fusion_masked - mean_baseline       23     0.0461     -0.0006       0.0927         0.0024          0.0888      0.0233    0.4270       fusion vs training-mean baseline           0.0233
  MAE_Arousal fusion_masked - mean_baseline       23     0.0937      0.0482       0.1392         0.0537          0.1377      0.0000    0.8903       fusion vs training-mean baseline           0.0001
MAE_Dominance fusion_masked - mean_baseline       23     0.0945      0.0498       0.1392         0.0523          0.1359      0.0008    0.9143       fusion vs training-mean baseline           0.0017
   R2_Valence    fusion_masked - eeg_masked       23    -0.0608     -0.1157      -0.0059        -0.1138         -0.0127      0.0149   -0.4787                fusion benefit over EEG           0.0297
   R2_Arousal    fusion_masked - eeg_masked       23    -0.1158     -0.2365       0.0049        -0.2310         -0.0144      0.0327   -0.4148                fusion benefit over EEG           0.0327
 R2_Dominance    fusion_masked - eeg_masked       23    -0.1090     -0.1896      -0.0284        -0.1852         -0.0349      0.0035   -0.5846                fusion benefit over EEG           0.0104
   R2_Valence    fusion_masked - ecg_masked       23     0.0012     -0.0428       0.0453        -0.0397          0.0403      0.9881    0.0119                fusion benefit over ECG           0.9881
   R2_Arousal    fusion_masked - ecg_masked       23    -0.1439     -0.2730      -0.0148        -0.2734         -0.0333      0.0384   -0.4821                fusion benefit over ECG           0.1151
 R2_Dominance    fusion_masked - ecg_masked       23    -0.1131     -0.2829       0.0567        -0.2576          0.0541      0.0449   -0.2881                fusion benefit over ECG           0.1151
   R2_Valence     eeg_masked - eeg_unmasked       23     0.0268     -0.0135       0.0671        -0.0094          0.0658      0.2861    0.2879 length-aware vs unmasked pooling (EEG)           0.2861
   R2_Arousal     eeg_masked - eeg_unmasked       23    -0.1184     -0.1942      -0.0426        -0.1900         -0.0522      0.0019   -0.6752 length-aware vs unmasked pooling (EEG)           0.0038
 R2_Dominance     eeg_masked - eeg_unmasked       23    -0.1560     -0.2310      -0.0811        -0.2254         -0.0872      0.0003   -0.9000 length-aware vs unmasked pooling (EEG)           0.0010
   R2_Valence       eeg_unmasked - eeg_orig       23     0.0246     -0.0309       0.0801        -0.0228          0.0783      0.4452    0.1916         scaling effect (EEG, unmasked)           1.0000
   R2_Arousal       eeg_unmasked - eeg_orig       23     0.0094     -0.0989       0.1178        -0.0808          0.1195      0.7314    0.0377         scaling effect (EEG, unmasked)           1.0000
 R2_Dominance       eeg_unmasked - eeg_orig       23     0.0050     -0.1013       0.1114        -0.0898          0.1068      0.7314    0.0204         scaling effect (EEG, unmasked)           1.0000
   R2_Valence    eeg_masked - mean_baseline       23    -0.0395     -0.0961       0.0170        -0.0927          0.0125      0.1895   -0.3024          EEG vs training-mean baseline           0.1895
   R2_Arousal    eeg_masked - mean_baseline       23    -0.2303     -0.3588      -0.1017        -0.3479         -0.1144      0.0010   -0.7746          EEG vs training-mean baseline           0.0020
 R2_Dominance    eeg_masked - mean_baseline       23    -0.2862     -0.4025      -0.1699        -0.3944         -0.1793      0.0000   -1.0645          EEG vs training-mean baseline           0.0000
   R2_Valence fusion_masked - mean_baseline       23    -0.1003     -0.1621      -0.0386        -0.1578         -0.0454      0.0035   -0.7027       fusion vs training-mean baseline           0.0035
   R2_Arousal fusion_masked - mean_baseline       23    -0.3461     -0.5312      -0.1609        -0.5396         -0.1970      0.0000   -0.8083       fusion vs training-mean baseline           0.0000
 R2_Dominance fusion_masked - mean_baseline       23    -0.3952     -0.5287      -0.2617        -0.5172         -0.2748      0.0000   -1.2804       fusion vs training-mean baseline           0.0000

## Seed stability

          arm dimension  n_seeds  mean_MAE_over_seeds  sd_across_seeds  min_seed  max_seed
mean_baseline   Valence        5                1.115            0.000     1.115     1.115
mean_baseline   Arousal        5                0.914            0.000     0.914     0.914
mean_baseline Dominance        5                0.919            0.000     0.919     0.919
     eeg_orig   Valence        5                1.173            0.022     1.148     1.199
     eeg_orig   Arousal        5                0.927            0.019     0.906     0.956
     eeg_orig Dominance        5                0.919            0.014     0.902     0.933
 eeg_unmasked   Valence        5                1.144            0.020     1.112     1.161
 eeg_unmasked   Arousal        5                0.939            0.014     0.920     0.956
 eeg_unmasked Dominance        5                0.921            0.015     0.902     0.939
   eeg_masked   Valence        5                1.127            0.028     1.098     1.168
   eeg_masked   Arousal        5                0.984            0.024     0.963     1.018
   eeg_masked Dominance        5                0.980            0.032     0.942     1.028
   ecg_masked   Valence        5                1.183            0.033     1.152     1.233
   ecg_masked   Arousal        5                0.964            0.040     0.933     1.035
   ecg_masked Dominance        5                0.972            0.036     0.913     1.009
fusion_masked   Valence        5                1.161            0.037     1.131     1.223
fusion_masked   Arousal        5                1.008            0.038     0.947     1.052
fusion_masked Dominance        5                1.014            0.044     0.937     1.042

## Sign of fusion - EEG MAE difference by seed

dimension  seeds  seeds_fusion_worse  seeds_fusion_better                     mean_diff_per_seed
  Valence      5                   5                    0 +0.021, +0.055, +0.033, +0.028, +0.037
  Arousal      5                   4                    1 +0.006, +0.035, +0.053, -0.021, +0.049
Dominance      5                   4                    1 +0.013, +0.053, +0.056, -0.005, +0.054
