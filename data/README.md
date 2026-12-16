# Data

All three portfolios come from the R package CASdatasets (version 1.2-1). They are not
redistributed here. To create the CSV files used by the code:

```r
# from this data/ folder, in R or RStudio
source("export_casdatasets.R")
```

This writes `casdata_export/` with:

| File | Rows | Used for |
| --- | --- | --- |
| `freMTPL2freq.csv.gz` | 677,991 | freMTPL2 (France) |
| `ausprivauto0405.csv.gz` | 67,856 | ausprivauto0405 (Australia) |
| `beMTPL97.csv.gz` | 163,212 | not used by the experiments (see below) |
| `freMTPL2sev.csv.gz` | 26,444 | not used |

`freMTPL2` was revised in CASdatasets 1.2-1 (September 2024); older versions have 678,013 rows.
The script accepts both, but the paper uses version 1.2-1.

For beMTPL97 the experiments use the copy of the data shipped with the authors' ANAM code
(`third_party/Actuarial-NAM/data/beMTPL97.rda`), so that the reproduction matches their setup.
