# UNSW-NB15 dataset notes

The UNSW-NB15 dataset is a public network intrusion research dataset. This prototype currently demonstrates Bayesian updating with transparent illustrative likelihood ratios. It does not load, train on, or evaluate against the dataset.

For a research extension:
1. Obtain the dataset from the official UNSW research source.
2. Review the dataset's license and citation requirements.
3. Split data into training, validation, and test partitions.
4. Estimate conditional likelihoods from training data with smoothing.
5. Calibrate probabilities on validation data.
6. Report precision, recall, F1, ROC-AUC, PR-AUC, and calibration results on held-out test data.

Do not describe the current illustrative model as trained or empirically accurate.
