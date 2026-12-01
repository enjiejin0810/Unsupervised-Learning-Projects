# Project 2 — Dimensionality Reduction of High-Dimensional Human Activity Data

## Research question

How effectively can linear and nonlinear dimensionality reduction preserve the variance, distance relationships and local neighborhood structure of high-dimensional smartphone sensor data?

## Dataset

UCI Human Activity Recognition Using Smartphones (dataset 240): https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones

The source describes 10,299 observations, 561 engineered sensor features, six activities and 30 participants. Activity and subject identifiers are metadata, not input features. Preserve the official training/test split and participant IDs. Use activity labels only for retrospective visualization or a separately documented evaluation, never as input to dimensionality reduction.

## Workflow

1. Dataset acquisition, schema validation and exploratory audit.
2. PCA and centered SVD, explained variance and reconstruction error.
3. Metric MDS and Isomap, with t-SNE as a nonlinear visualization comparison.
4. Quantitative comparison on a common reproducible subset: distance preservation, neighborhood preservation, and runtime; optional UMAP if dependencies are compatible.
5. Interpretation, sensitivity analysis, limitations and final English report.

The analysis will distinguish in-sample descriptive embeddings from methods that can transform held-out subjects. Distance-based comparisons will use a common feature representation and sample.

## Setup

Reuse the repository's existing Python virtual environment and Project 1 dependencies. No additional libraries are necessary for the initial notebook.

Download the official ZIP from the dataset page in a browser. Extract it under `data/raw/`. If the archive contains another ZIP named UCI HAR Dataset.zip, extract that too. The notebook recursively locates the folder that contains `features.txt`, `activity_labels.txt`, `train/X_train.txt` and `test/X_test.txt`.

Run `notebooks/01_data_exploration.ipynb` first. The original source stays unmodified; local processed files are excluded from Git.

## Status

Initial scaffold only. Dataset counts above are source metadata; computed audit and model results must be verified by notebook execution.
