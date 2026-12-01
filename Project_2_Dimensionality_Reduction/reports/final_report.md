# Dimensionality Reduction of High-Dimensional Human Activity Data

## Abstract

This study compares linear and nonlinear dimensionality reduction using the UCI Human Activity Recognition Using Smartphones dataset, which contains 10,299 observations described by 561 sensor-derived features. Principal component analysis (PCA), covariance eigendecomposition and centered singular value decomposition (SVD) are first investigated on the official training partition. Centered PCA retains 95.05% of training variance using 67 components, reducing the feature dimension by 88.06%, and achieves a reconstruction RMSE of 0.073881 on held-out participants in original normalized feature units. A separate two-dimensional embedding experiment on 1,000 training observations compares PCA, classical multidimensional scaling (MDS), metric MDS, Isomap and t-SNE. PCA and classical MDS achieve the highest pairwise distance rank correlation (0.9580), metric MDS achieves the lowest scale-adjusted stress (0.1938), and t-SNE achieves the highest trustworthiness (0.9760 at evaluation neighborhood size 10). Parameter sensitivity experiments demonstrate that neighborhood size and perplexity affect the balance between global and local preservation. The findings support selecting dimensionality reduction methods according to the analytical objective rather than a universal ranking.

## 1. Introduction

High-dimensional sensor data can contain correlated and redundant features, complicating visualization and increasing computational and storage costs. Dimensionality reduction seeks a lower-dimensional representation that preserves important properties of the observations.

The main research question is: **How effectively can linear and nonlinear dimensionality reduction preserve the variance, global distance relationships and local neighborhood structure of high-dimensional smartphone sensor data?**

The study distinguishes three objectives: compression with reconstruction, preservation of global relationships, and exploratory visualization of local structure. Activity labels are excluded from all model inputs, parameter selection and unsupervised evaluation; they are used only to describe and color the observations.

## 2. Dataset and experimental design

The UCI Human Activity Recognition Using Smartphones dataset provides 561 engineered sensor features and six activity categories. The original source feature values are normalized. The official training and test partitions are kept separate by participant.

| Activity | Training | Test | Total |
|---|---:|---:|---:|
| Laying | 1,407 | 537 | 1,944 |
| Sitting | 1,286 | 491 | 1,777 |
| Standing | 1,374 | 532 | 1,906 |
| Walking | 1,226 | 496 | 1,722 |
| Walking downstairs | 986 | 420 | 1,406 |
| Walking upstairs | 1,073 | 471 | 1,544 |
| **Total** | **7,352** | **2,947** | **10,299** |

The initial notebook validates the feature count, finite numerical values, label identifiers and participant-disjoint partitions. Stable numerical feature identifiers are used as column names while the original feature names are retained as metadata. Repeated feature names alone are not a reason to remove columns. The notebook also audits repeated rows, constant columns, feature variance and pairwise correlations. No activity or participant identifiers enter the input matrix.

Two experimental designs are used:

1. PCA and SVD are fitted on all 7,352 training observations. Reconstruction is assessed on the 2,947 test observations from held-out participants. Preprocessing is fitted on training data only.
2. Five two-dimensional embeddings are compared on the same randomly selected 1,000 observations from the training partition (base seed 42). This experiment is in-sample and descriptive. Parameter sensitivity analyses reuse the exact same subset.

The distinction is important: an in-sample embedding score is not evidence of reconstruction quality or generalization to new participants.

## 3. Linear dimensionality reduction

### 3.1 PCA and SVD

Let X be the training feature matrix, n its number of rows, and Z the matrix obtained by subtracting the training feature means. The sample covariance matrix is C = ZᵀZ/(n − 1). PCA selects the eigenvectors associated with the largest eigenvalues of C. Projecting onto the first r eigenvectors produces r principal component scores.

For the centered singular value decomposition Z = UΣVᵀ, the covariance matrix is VΣ²Vᵀ/(n − 1). Its eigenvalues are therefore λⱼ = σⱼ²/(n − 1), and the principal directions correspond to the right singular vectors. Signs of eigenvectors are arbitrary, and repeated eigenvalues may admit multiple equivalent bases.

The experiment compares centered PCA on the original normalized features with PCA after additional unit-variance standardization. The latter changes the relative weight of features. Its scaler is fitted only on training observations.

### 3.2 Numerical verification

| Component | Covariance eigenvalue | SVD eigenvalue | PCA eigenvalue |
|---|---:|---:|---:|
| 1 | 34.823630 | 34.823630 | 34.823630 |
| 2 | 2.735046 | 2.735046 | 2.735046 |
| 3 | 2.294393 | 2.294393 | 2.294393 |
| 4 | 1.043775 | 1.043775 | 1.043775 |
| 5 | 0.943517 | 0.943517 | 0.943517 |

The maximum absolute covariance–SVD eigenvalue difference is approximately 7.99 × 10⁻¹⁵, and the maximum PCA–SVD difference is approximately 2.13 × 10⁻¹⁴. All numerical equivalence checks pass. These differences are consistent with floating-point rounding rather than a substantive difference between the decompositions.

### 3.3 Variance retention

| Target training variance | Centered PCA components | Actual retained variance | Standardized PCA components | Actual retained variance |
|---|---:|---:|---:|---:|
| 80% | 10 | 80.50% | 26 | 80.18% |
| 90% | 34 | 90.09% | 63 | 90.05% |
| 95% | 67 | 95.05% | 102 | 95.08% |
| 99% | 155 | 99.01% | 179 | 99.02% |

Centered PCA retains 95.05% of training variance with 67 components. This removes 494 of the 561 feature dimensions, a reduction of 88.06%. Standardized PCA requires 102 components to exceed its own 95% threshold.

The scree plots show a dominant first principal component. The first two components retain 67.47% of centered-original training variance and 57.36% of standardized training variance. These ratios refer to different feature geometries and are not directly interchangeable measures of information quality. The dimension reduction percentage is not a measured file-size reduction.

### 3.4 Held-out reconstruction

The test observations are projected using the training mean and principal directions, then reconstructed using the retained components. For the standardized model, inverse scaling returns reconstructions to the original normalized feature units. RMSE is computed over all test observation-feature entries. Relative squared error divides reconstruction SSE by the SSE of predicting the training feature mean for every test observation.

| Components | Centered PCA test RMSE | Standardized PCA test RMSE |
|---:|---:|---:|
| 2 | 0.176906 | 0.179034 |
| 5 | 0.158330 | 0.161913 |
| 10 | 0.142909 | 0.149956 |
| 20 | 0.122121 | 0.135065 |
| 50 | 0.086710 | 0.103562 |
| 100 | 0.055113 | 0.069894 |
| 200 | 0.023968 | 0.029655 |
| 561 | approximately 0 | approximately 0 |

At 67 components, centered PCA has a test RMSE of 0.073881 and relative squared error of 0.060406. Thus, it reduces squared reconstruction error by about 93.96% relative to the training-mean baseline on this held-out partition. This is not the same quantity as training explained variance.

At the common component counts shown above, centered PCA achieves lower reconstruction error in the original normalized units. This supports using centered PCA as the main compression baseline for this particular loss function. Standardization can nevertheless be appropriate when all original features should receive comparable variance-based weight.

### 3.5 Two-dimensional projection

The held-out PCA plots separate a broad dynamic-activity region (walking, walking upstairs and walking downstairs) from a broad static-activity region (sitting, standing and laying). Within each region, the activity colors overlap. Both preprocessing approaches produce this broad organization. The plots describe the learned representation; they do not measure classification accuracy.

## 4. Comparison of two-dimensional embeddings

### 4.1 Algorithms

All five methods use the identical centered 1,000-observation training subset and output two coordinates per observation. Centering does not alter Euclidean pairwise distances.

- **PCA:** orthogonally projects observations onto directions of maximum variance.
- **Classical MDS:** double-centers the squared Euclidean distance matrix and decomposes the resulting Gram matrix. For Euclidean inputs, its configuration is equivalent to PCA up to an orthogonal transformation.
- **Metric MDS:** iteratively minimizes a distance-based stress objective. The implementation uses two initializations and a maximum of 150 iterations.
- **Isomap:** constructs a nearest-neighbor graph, approximates geodesic distances by shortest paths and embeds the resulting distance matrix. The baseline uses 15 neighbors and a connected graph.
- **t-SNE:** represents neighborhood affinities as probability distributions and minimizes a Kullback–Leibler divergence between high- and low-dimensional affinities. The baseline uses perplexity 30, PCA initialization and a fixed seed.

### 4.2 Evaluation criteria

Global distance rank preservation is measured using Spearman correlation between original and embedded pairwise distances. Scale-adjusted stress measures the normalized residual between original distances d and rescaled embedded distances aδ, where a minimizes squared discrepancy:

a = (dᵀδ)/(δᵀδ)

Stress = ||d − aδ||₂ / ||d||₂

Lower stress is preferable. This common comparison metric is not necessarily the objective directly optimized by each algorithm.

Local structure is measured by trustworthiness, continuity and mean nearest-neighbor overlap at evaluation neighborhood sizes 10 and 30. Trustworthiness penalizes neighbors introduced in the embedding, whereas continuity penalizes original neighbors lost in the embedding. Neighbor overlap is the mean fraction of original nearest neighbors retained in the embedded space. These measures are computed without activity labels.

Fit time is recorded on the execution machine with linear algebra threads limited to four. It excludes shared distance computation and other preparation, and is not an end-to-end benchmark.

### 4.3 Results

| Metric | PCA | Classical MDS | Metric MDS | Isomap | t-SNE |
|---|---:|---:|---:|---:|---:|
| Distance Spearman | 0.958038 | 0.958038 | 0.942312 | 0.929458 | 0.812122 |
| Scale-adjusted stress | 0.257828 | 0.257828 | 0.193840 | 0.264656 | 0.283725 |
| Trustworthiness (k=10) | 0.901151 | 0.901151 | 0.910875 | 0.924921 | 0.976002 |
| Continuity (k=10) | 0.939010 | 0.939010 | 0.889376 | 0.950728 | 0.973097 |
| Neighbor overlap (k=10) | 0.163300 | 0.163300 | 0.170500 | 0.199000 | 0.520100 |
| Trustworthiness (k=30) | 0.904846 | 0.904846 | 0.915561 | 0.926955 | 0.957631 |
| Continuity (k=30) | 0.933664 | 0.933664 | 0.895183 | 0.947965 | 0.958490 |
| Neighbor overlap (k=30) | 0.286167 | 0.286167 | 0.296767 | 0.318600 | 0.506767 |
| Fit time (seconds) | 0.090126 | 0.091016 | 4.894043 | 0.151948 | 1.441134 |

PCA and classical MDS yield identical reported quality metrics, consistent with their theoretical equivalence for Euclidean distances. Metric MDS achieves the lowest common scale-adjusted stress, but PCA and classical MDS best preserve distance ranks. These are different aspects of global structure.

Isomap improves local trustworthiness, continuity and neighbor overlap relative to PCA at the tested neighborhood sizes. t-SNE achieves the highest local preservation scores: at k=10 it retains an average 52.01% of original nearest neighbors, approximately 3.18 times the PCA value. However, its global distance rank correlation is the lowest among the five baseline embeddings.

The activity-colored plots illustrate these trade-offs. PCA and classical MDS reveal the broad dynamic/static division. Isomap provides more visible structure among static activities. t-SNE produces stronger local groupings, including a visually separated laying region, but sitting and standing still overlap. Neither visible gaps nor inter-group distances in t-SNE should be treated as calibrated original-space distances.

## 5. Parameter sensitivity

### 5.1 Isomap neighborhood size

A disconnected neighborhood graph prevents the intended single geodesic embedding. The sensitivity experiment explicitly records graph connectivity and skips disconnected configurations rather than silently connecting them.

| Neighbors | Connected components | Distance Spearman | Stress | Trustworthiness (k=10) | Continuity (k=10) | Neighbor overlap (k=10) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 3 | — | — | — | — | — |
| 10 | 1 | 0.91081 | 0.29096 | 0.91025 | 0.93888 | 0.1677 |
| 15 | 1 | 0.92946 | 0.26466 | 0.92492 | 0.95073 | 0.1990 |
| 20 | 1 | 0.93447 | 0.24896 | 0.91209 | 0.93774 | 0.1699 |
| 30 | 1 | 0.93630 | 0.24866 | 0.91524 | 0.93780 | 0.1756 |
| 50 | 1 | 0.93585 | 0.25307 | 0.91152 | 0.93566 | 0.1640 |
| 80 | 1 | 0.94308 | 0.24605 | 0.91619 | 0.93808 | 0.1768 |
| 120 | 1 | 0.94371 | 0.25393 | 0.91417 | 0.94040 | 0.1707 |

At five neighbors, the graph has three connected components. All tested configurations from ten neighbors onward are connected. Global rank preservation generally improves with larger neighborhoods, but local scores do not improve monotonically. Fifteen neighbors maximizes all three reported local preservation measures among the tested Isomap configurations and remains the main local-structure baseline. Eighty neighbors minimizes stress, while 120 maximizes distance rank correlation. Larger graphs can introduce shortcuts that change estimated geodesic relationships.

### 5.2 t-SNE perplexity and initialization

Five perplexities are evaluated with three random initializations each (seeds 42, 43 and 44). The initialization differs from the PCA-initialized baseline in Section 4. All reported values in the following table are means except the stated standard deviation.

| Perplexity | Distance Spearman | Stress | Trustworthiness (k=10) | Trustworthiness SD | Continuity (k=10) |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.59120 | 0.36638 | 0.97108 | 0.00050 | 0.96233 |
| 15 | 0.71943 | 0.31536 | 0.97610 | 0.00019 | 0.96984 |
| 30 | 0.81342 | 0.27889 | 0.97637 | 0.00018 | 0.97245 |
| 50 | 0.87861 | 0.26202 | 0.97740 | 0.00035 | 0.97355 |
| 80 | 0.89762 | 0.27824 | 0.97689 | 0.00101 | 0.97550 |

Mean distance rank correlation increases as perplexity rises across the tested grid. Trustworthiness remains above 0.97 for every configuration, while the mean nearest-neighbor overlap curve peaks near perplexity 15 and declines at larger values. Perplexity 50 yields the lowest mean stress and highest mean trustworthiness; perplexity 80 yields the highest mean distance rank correlation and continuity.

Across random initializations, mean pairwise overlap of the embedded ten-neighbor sets is approximately 0.77–0.86, as read from the stability plot. This is a different measure from overlap with original-space neighbors. It indicates substantial but imperfect consistency of local relationships across the three runs. Error bars in the sensitivity plots represent sample standard deviations across seeds, not confidence intervals.

Perplexity 30 is retained as a representative intermediate setting for comparison, rather than claimed as universally optimal. Settings in the 15–50 range illustrate alternative trade-offs. Exact seed-stability and neighbor-overlap values are available in the generated CSV tables; the report does not assign false precision to columns obscured in the observed notebook screenshots.

## 6. Practical implications and method selection

| Analytical objective | Supported choice in this experiment | Reason |
|---|---|---|
| Compress features and reconstruct held-out observations | Centered PCA, 67 components | 95.05% training variance and held-out RMSE 0.073881 |
| Preserve global Euclidean distance ranks in two dimensions | PCA / classical MDS | Highest Spearman correlation, 0.9580 |
| Approximate global distance magnitudes | Metric MDS | Lowest baseline scale-adjusted stress, 0.1938 |
| Explore nonlinear manifold structure | Isomap, 15 neighbors | Connected graph and strongest tested Isomap local scores |
| Explore local neighborhoods visually | t-SNE, representative perplexity 30 | Strongest baseline local scores, with parameter sensitivity acknowledged |

For a sensor analytics workflow, PCA provides a compact representation with a reusable transformation and reconstruction procedure. A local nonlinear embedding can assist exploratory inspection of activity patterns. The experiment does not demonstrate improved downstream classification accuracy, actual device memory savings, or real-time deployment feasibility. Those outcomes would require separate tests.

## 7. Limitations and future work

The dataset contains engineered sensor-window features rather than independent raw sensor readings. Observations from the same participant may be dependent. The official participant-disjoint split is respected in the PCA experiment, but the nonlinear comparison and sensitivity experiments use one training subset. Repeated t-SNE seeds measure initialization sensitivity rather than variation across participants or independent samples.

The results depend on the chosen original normalized Euclidean geometry. Standardization changes feature weighting; its alternative geometry could produce different nonlinear embeddings. The analysis does not measure uncertainty across repeated random subsets. Fit times are machine-specific and exclude shared preparation. The metric MDS and t-SNE results are in-sample configurations, not evidence of out-of-sample transformation or reconstruction. Two-dimensional plots necessarily discard information, and activity-colored visual separation cannot establish classification performance. Neighbor-rank ties may affect local metrics.

Future work could compare repeated subject-aware samples, additional feature weighting schemes, nonmetric MDS or UMAP, and downstream models fitted with different numbers of principal components. These would be extensions rather than methods already evaluated in this report.

## 8. Conclusion

Dimensionality reduction is effective on the high-dimensional HAR data, but effectiveness depends on the objective. Centered PCA reduces 561 features to 67 while retaining more than 95% of training variance and provides low reconstruction error on held-out participants. Covariance eigendecomposition and centered SVD numerically verify the PCA solution. In two dimensions, PCA and classical MDS preserve global distance ranks particularly well, metric MDS better fits distance magnitudes under the common stress measure, and t-SNE better preserves local neighborhoods. Isomap and t-SNE sensitivity experiments show why connectivity and parameter choices must be explicitly investigated. No single method dominates every criterion.

## 9. Reproducibility

Obtain the dataset from the official UCI page, extract it under `data/raw/`, install the repository Python dependencies, and run the notebooks in order:

1. [Initial Data Exploration](../notebooks/01_data_exploration.ipynb)
2. [PCA and Centered SVD](../notebooks/02_pca_svd.ipynb)
3. [Nonlinear Dimensionality Reduction](../notebooks/03_nonlinear_dimensionality_reduction.ipynb)
4. [Parameter Sensitivity](../notebooks/04_parameter_sensitivity.ipynb)

Intermediate files are generated in `data/processed/` and figures in `reports/figures/`. The Git ignore rules exclude these generated files; the notebooks recreate them. Numerical results in this report are based on the observed local execution outputs. Plot files and executed notebooks should be preserved separately or committed as appropriate for submission.

## References

- UCI Machine Learning Repository. *Human Activity Recognition Using Smartphones*. https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones
- Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed. Springer.
- Torgerson, W. S. (1952). Multidimensional scaling: I. Theory and method. *Psychometrika*, 17, 401–419.
- Kruskal, J. B. (1964). Multidimensional scaling by optimizing goodness of fit to a nonmetric hypothesis. *Psychometrika*, 29, 1–27.
- Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear dimensionality reduction. *Science*, 290, 2319–2323.
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.
