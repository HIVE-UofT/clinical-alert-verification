# Data sources and processing

The source files are downloaded directly from the UCI Machine Learning Repository by ensembles/acquire.py. The repository contains analysis code, derived statistics, test digests, synthetic probes and limited worked examples. It excludes source datasets, patient identifiers, test-row mappings, complete prediction vectors and fitted study models.

## Datasets distributed under CC BY 4.0

The following three UCI datasets are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The analyses and figure inputs are derived from the source data. The original providers have not endorsed this work.

* Wolberg W, Mangasarian O, Street N, Street W. [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI, 1993. The identifier was excluded and malignant diagnosis was coded as the positive class.
* Janosi A, Steinbrunn W, Pfisterer M, Detrano R. [Heart Disease](https://doi.org/10.24432/C52P4X). UCI, 1989. The analysis used the processed Cleveland subset and grouped diagnosis codes above zero.
* Clore J, Cios K, DeShazo J, Strack B. [Diabetes 130-US Hospitals for Years 1999-2008](https://doi.org/10.24432/C5230J). UCI, 2014. The first row in file order for each patient was retained. Eight numerical fields and the lower age-band endpoint were used with readmission within 30 days as the outcome. The forest split example in Figure 1 is derived from this dataset.

## SUPPORT2

The analysis used the [UCI SUPPORT2 file](https://archive.ics.uci.edu/dataset/880/support2), with 15 numerical inputs and in-hospital death as the outcome. See the [provider's terms and attribution instructions](https://hbiostat.org/data/).

Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics.

Knaus WA, Harrell FE, Lynn J, et al. The SUPPORT prognostic model. Objective estimates of survival for seriously ill hospitalized adults. Ann Intern Med. 1995, 122(3), 191–203.

## Processing

For each dataset the code made 30 stratified 60/40 training and test splits with seeds 2028 through 2057. Median imputation and standardisation parameters were fitted on each training partition and applied to both partitions. Repeated test appearances are counted in comparison totals. The code records the preprocessing choices in ensembles/prep.py.

The source data remain subject to the providers' terms. Third-party software is installed separately and remains subject to its own licences. Generated working files under runs/ should stay outside the public release.
