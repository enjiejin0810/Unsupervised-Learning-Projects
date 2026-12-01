# Customer Segmentation Based on Online Retail Transaction Data

## Abstract

This study applies unsupervised learning to the UCI Online Retail dataset to identify customer segments based on purchasing behaviour. After preparing a positive-sales sample of 392,692 transaction lines, Recency, Frequency and Monetary (RFM) features were constructed for 4,338 customers. The analysis compares K-Means, Ward hierarchical clustering and sample-fitted Partitioning Around Medoids (PAM), using internal validation metrics and a K-Means stability analysis. A two-cluster K-Means solution on log-transformed and standardized RFM features was selected as the main segmentation. It achieved a silhouette score of 0.4266, a Calinski–Harabasz index of 4376.83 and a mean adjusted Rand index of 0.9943 against the baseline under 80% subsampling. The more active, higher-spending segment contained 38.45% of customers but accounted for 85.13% of recorded positive purchase value. The results provide a descriptive basis for differentiated customer management strategies, subject to the limitations of historical data and internal validation.

## 1. Introduction

Retail customers differ in purchasing recency, frequency and expenditure. Treating them as a homogeneous population may conceal behavioural differences that are useful for customer relationship management.

The research question is: **Can customers be grouped into interpretable segments based on their purchasing behaviour, and what business actions could be associated with these segments?**

The objectives are to construct customer-level behavioural features, assess clustering tendency, compare alternative algorithms, evaluate the robustness of candidate partitions, and interpret the resulting segments in business terms. No predefined customer labels are used.

## 2. Dataset and data preparation

The dataset is the UCI Online Retail dataset, covering transactions from 1 December 2010 to 9 December 2011. The original workbook contains 541,909 transaction lines and eight variables: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID and Country.

### 2.1 Data-quality audit

| Audit indicator | Count |
|---|---:|
| Original transaction lines | 541,909 |
| Exact duplicate rows | 5,268 |
| Missing CustomerID | 135,080 |
| Missing Description | 1,454 |
| Cancellation invoice lines | 9,288 |
| Non-positive Quantity | 10,624 |
| Non-positive UnitPrice | 2,517 |
| Distinct non-missing customer IDs | 4,372 |
| Distinct invoice numbers | 25,900 |
| Distinct country labels | 38 |

Approximately 24.93% of transaction lines lack a customer identifier. Such records cannot be attributed reliably to an individual customer. The audit categories overlap and must not be added together to calculate the number of excluded lines.

### 2.2 Positive-sales analytical sample

The baseline sample excludes cancellation invoices (invoice numbers beginning with C), missing customer identifiers or transaction dates, non-positive quantities or prices, and exact duplicate records. The line purchase value is calculated as Quantity multiplied by UnitPrice.

The resulting sample contains 392,692 transaction lines (72.46% of the original lines) and 4,338 customers. A total of 149,217 lines are excluded. The original workbook remains unchanged.

This is a deliberate positive-sales definition, not an assertion that returns, cancellations or anonymous transactions are invalid. Exact duplicate lines may also represent legitimate repeated purchases; their removal is an analytical assumption rather than a verified identification of erroneous records.

## 3. RFM feature engineering

Transaction lines are aggregated by CustomerID. The reference date is 10 December 2011, one calendar day after the last observed transaction date.

- **Recency (R):** number of calendar days between the reference date and the customer's most recent positive purchase.
- **Frequency (F):** number of distinct positive-sales invoice numbers associated with the customer.
- **Monetary (M):** sum of positive line purchase values in GBP.

CustomerID is retained as an identifier but excluded from clustering. Validation confirms unique customer rows, finite positive features, and agreement between aggregate Monetary and the transaction-level purchase total.

| Feature | Mean | Median | Standard deviation | Minimum | Maximum | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| Recency (days) | 93.06 | 51 | 100.01 | 1 | 374 | 1.2458 |
| Frequency (invoices) | 4.27 | 2 | 7.70 | 1 | 209 | 12.0670 |
| Monetary (GBP) | 2,048.69 | 668.57 | 8,985.23 | 3.75 | 280,206.02 | 19.3394 |

All three features are right-skewed, particularly Frequency and Monetary. Their scales also differ substantially. Direct use of unscaled values could allow large monetary differences to dominate Euclidean distances.

The primary representation applies log1p, x' = ln(1 + x), to each RFM feature and then standardizes each transformed feature to zero mean and unit variance. Standardization of raw RFM features is retained as a sensitivity comparison. Log transformation compresses large observations without removing customers. It is not intended to impose a normality requirement on K-Means.

## 4. Methodology

### 4.1 Clustering tendency

The Hopkins statistic is evaluated ten times using 200 sampled observations per repetition and uniformly generated reference points within the feature-wise bounding box. The implementation uses H = U / (U + W), where U and W are sums of nearest-neighbour distances raised to the feature-space dimension for artificial and observed points, respectively. Under this convention, values approaching one suggest departure from spatial randomness in the direction associated with clustering tendency.

### 4.2 Candidate algorithms

The main comparison evaluates k = 2 to 8 in the log-transformed standardized feature space.

- **K-Means:** minimizes within-cluster squared Euclidean distances to centroids; 20 initializations are used for each fit.
- **Ward hierarchical clustering:** merges clusters to minimize the increase in within-cluster variance.
- **Sample-fitted PAM:** applies the BUILD and SWAP phases of PAM to a fixed random sample of 600 customers and assigns all customers to their nearest fitted medoid. This is a computational approximation, not full-dataset PAM or a complete CLARA procedure.

K-Means is also fitted to standardized raw RFM features to examine sensitivity to preprocessing. Randomized procedures use a fixed base seed of 42 for reproducibility.

### 4.3 Internal validation and stability

Silhouette measures within-cluster cohesion relative to separation from other clusters. Calinski–Harabasz (CH) compares between-cluster dispersion with within-cluster dispersion. Davies–Bouldin (DB) measures relative cluster scatter and separation. Higher silhouette and CH and lower DB are preferred. K-Means inertia is also recorded across k.

Silhouette is evaluated on a common fixed random subset of 1,500 customers, while CH and DB use all 4,338 customers. Metrics across different feature representations are not directly equivalent because the geometry changes.

K-Means stability is evaluated for k = 2, 3 and 4 using ten full-data refits with different seeds and ten 80% subsample refits. For each subsample, the scaler and model are fitted on that subsample and labels are predicted for the full cohort. Adjusted Rand Index (ARI) compares the partitions with the saved baseline and with one another, correcting for chance and ignoring label permutations.

## 5. Results

### 5.1 Hopkins statistic

| Representation | Mean | Standard deviation | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Standardized raw RFM | 0.996080 | 0.008250 | 0.979138 | 0.999998 |
| Log1p + standardization | 0.999346 | 0.000483 | 0.998103 | 0.999762 |

Both representations depart strongly from the chosen uniform reference model. The extremely high values should be interpreted cautiously: outliers, correlated features and discrete invoice counts can create large empty regions in the reference bounding box. Hopkins does not establish a unique number of clusters or prove the existence of naturally separated groups.

### 5.2 Algorithm comparison

The best silhouette candidate for each algorithm in the primary representation occurred at k = 2.

| Method | k | Silhouette | CH | DB | Smallest cluster |
|---|---:|---:|---:|---:|---:|
| K-Means | 2 | 0.4266 | 4376.83 | 0.8913 | 1,668 |
| Sample-fitted PAM | 2 | 0.4302 | 4301.62 | 0.8804 | 1,477 |
| Ward | 2 | 0.3971 | 3091.29 | 0.8353 | 878 |

PAM has a slightly higher silhouette than K-Means (a difference of 0.0036), whereas K-Means has the highest CH among these candidates. Ward has the lowest DB. There is no unanimous winner across the three indices. K-Means provides competitive internal scores, relatively balanced group sizes, computational simplicity and a straightforward mechanism for assigning new observations. Its silhouette indicates moderate separation rather than perfectly distinct clusters.

### 5.3 Stability of K-Means

| k | Experiment | Mean ARI vs baseline | Minimum ARI vs baseline | Mean pairwise ARI |
|---|---|---:|---:|---:|
| 2 | Full-data seed variation | 1.0000 | 1.0000 | 1.0000 |
| 2 | 80% subsampling | 0.9943 | 0.9834 | 0.9911 |
| 3 | Full-data seed variation | 0.9944 | 0.9896 | 0.9938 |
| 3 | 80% subsampling | 0.9636 | 0.9009 | 0.9406 |
| 4 | Full-data seed variation | 0.9574 | 0.9321 | 0.9499 |
| 4 | 80% subsampling | 0.9066 | 0.8542 | 0.8801 |

The two-cluster K-Means partition is the most stable among the tested K-Means candidates. The ten full-data seed refits reproduce the baseline partition up to label permutation, and subsample refits remain highly consistent. More detailed partitions may offer finer distinctions but are less robust under the tested perturbations.

**Model selection:** K-Means with k = 2, fitted to log-transformed standardized RFM features, is selected as the primary segmentation. This is a pragmatic choice based on the observed internal metrics, K-Means stability and interpretability. Stability has not been compared across all three algorithms, and the result is not proof of a globally optimal segmentation.

### 5.4 PCA visualization

The first two principal components explain 75.12% and 18.74% of the variance, respectively, for a cumulative 93.86%.

| Feature | PC1 coefficient | PC2 coefficient |
|---|---:|---:|
| Recency | -0.5123 | 0.8495 |
| Frequency | 0.6178 | 0.2624 |
| Monetary | 0.5966 | 0.4577 |

PC1 is associated with more recent purchasing, higher purchase frequency and larger monetary value in the displayed sign convention. PC2 captures additional variation, with a large Recency coefficient. PCA is used for visualization only: the clustering models are fitted in the three-dimensional transformed RFM space. The scatter plots show the partitions along a largely continuous behavioural structure, not necessarily distinct natural populations.

## 6. Customer profiling and business implications

### 6.1 Selected two-cluster segmentation

| Indicator | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Customers | 1,668 | 2,670 |
| Customer share | 38.45% | 61.55% |
| Mean Recency (days) | 26.45 | 134.67 |
| Median Recency (days) | 17 | 96 |
| Mean Frequency (invoices) | 8.44 | 1.67 |
| Mean Monetary (GBP) | 4,535.74 | 494.98 |
| Median Monetary (GBP) | 2,058.17 | 362.01 |
| Total Monetary (GBP) | 7,565,611.80 | 1,321,597.09 |
| Monetary share | 85.13% | 14.87% |

**Cluster 0 — Active High-Value Customers.** This segment is characterized by more recent purchases, higher invoice frequency and substantially larger observed purchase value. It represents 38.45% of customers but contributes 85.13% of the positive purchase value in the analytical sample. Its mean purchase value per customer is approximately 9.16 times that of Cluster 1. Possible actions include retention campaigns, personalized recommendations and carefully targeted loyalty benefits.

**Cluster 1 — Less Active Low-Spending Customers.** This larger segment has less recent purchasing activity and lower average frequency and expenditure. Possible actions include carefully designed reactivation campaigns, reminders and targeted offers. However, the segment may include genuinely occasional customers or customers with different acquisition dates, rather than only customers at risk of churn.

These recommendations are hypotheses. The analysis does not measure customer lifetime value, margin, churn probabilities or the causal effect of marketing campaigns.

### 6.2 Alternative segmentations

The three-cluster solution distinguishes a high-frequency group (762 customers, mean Frequency 13.43), an intermediate group (1,700 customers, mean Frequency 3.37), and a less recent, infrequent group (1,876 customers, mean Frequency 1.36). The four-cluster solution additionally distinguishes a relatively recent but infrequent group (889 customers, mean Recency 21.98 days and mean Frequency 1.96). This may be commercially useful if further investigation supports separate treatment.

These finer partitions remain alternatives rather than the primary result because their observed K-Means stability is lower. No assumption is made that the clusters are nested or that they correspond to known customer types.

## 7. Limitations and future work

The analysis uses a single historical observation period and does not establish future purchasing behaviour. Missing customer IDs and the positive-sales restriction limit coverage; returns, cancellations and exact-duplicate treatment may affect the monetary estimates. Monetary represents gross observed positive purchase value in the retained sample, not net sales or profit.

The Hopkins reference distribution can exaggerate apparent clustering tendency in skewed, correlated or discrete data. Internal metrics and stability are conditional on the feature representation and model choices; the subsampling experiment predicts labels for the original cohort rather than an independent future cohort. The PAM comparison uses one training sample rather than repeated full-data medoid optimization.

Future work could test alternative duplicate and return treatments, compare scaling or feature weighting strategies, assess PAM sampling sensitivity, incorporate customer tenure or product diversity, and evaluate segment stability across time windows. Marketing interventions could then be tested with appropriate controlled experiments.

## 8. Conclusion

The study demonstrates a reproducible unsupervised-learning workflow from transaction preparation to customer segmentation. Across the tested candidates, the two-cluster K-Means model balances competitive internal validation with particularly strong empirical stability and a clear behavioural interpretation. A relatively small active, higher-spending customer segment accounts for most observed positive purchase value, suggesting differentiated retention and reactivation strategies as potential applications. The findings are descriptive and should be validated before operational deployment.

## 9. Reproducibility

From the repository root, install the dependencies listed in `Project_1_Clustering/requirements.txt`, obtain the original UCI workbook using `src/download_data.py` or the official dataset page, and run the notebooks in sequence:

1. [Initial Data Exploration](../notebooks/01_data_exploration.ipynb)
2. [RFM Feature Engineering](../notebooks/02_rfm_feature_engineering.ipynb)
3. [Clustering Analysis](../notebooks/03_clustering_analysis.ipynb)
4. [Cluster Stability and Customer Profiling](../notebooks/04_cluster_profiling.ipynb)

The notebooks generate intermediate CSV files, evaluation tables and visualizations locally. Raw and derived data are excluded from version control. The figures generated in Notebook 04 are saved locally in `reports/figures/`. Reported numerical findings are based on the observed notebook execution outputs; the scripts regenerate the full tables.

## References

- Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.
- Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics, 3*(1), 1–27.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-1*(2), 224–227.
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*, 193–218.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.
