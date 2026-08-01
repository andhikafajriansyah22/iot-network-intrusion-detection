# Results

## Feature Selection Experiment

This experiment evaluates how the number of selected features affects the performance of the Random Forest classifier for IoT intrusion detection. The objective is to identify the optimal number of features that provides the highest classification accuracy while reducing unnecessary information.

---

## Accuracy Results

| Number of Selected Features | Accuracy |
|-----------------------------|---------:|
| 10 | 0.593 |
| 15 | 0.673 |
| 20 | 0.745 |
| 25 | 0.752 |
| 30 | 0.756 |
| 35 | 0.755 |
| 39 | 0.756 |

---

## Accuracy Curve

The following figure illustrates the relationship between the number of selected features and the achieved classification accuracy.

![Feature Selection Accuracy](../results/feature_selection_accuracy.png)

---

## Best Result

The highest classification accuracy was achieved using **39 selected features**.

| Metric | Value |
|---------|-------|
| Model | Random Forest |
| Selected Features | 39 |
| Accuracy | **75.66%** |

---

## Observation

Several important observations can be made from the experimental results:

- Using only **10 features** resulted in relatively low classification accuracy (59.3%).
- Increasing the number of selected features significantly improved model performance.
- Accuracy increased rapidly between **10 and 20 selected features**, indicating that many important predictive features were included in this range.
- After approximately **30 selected features**, the improvement became marginal.
- The highest accuracy (**75.66%**) was achieved when using **all 39 selected features**.
- These results suggest that removing too many features can reduce predictive performance, while retaining the complete feature set provides the most reliable intrusion detection.

---

## Conclusion

The feature selection experiment demonstrates that feature selection has a significant impact on model performance. Although reducing the number of features decreases computational complexity, the best predictive performance was obtained using the complete feature set.

For this dataset, the Random Forest classifier achieves its highest accuracy when all **39 features** are retained. Therefore, the full feature set was selected as the optimal configuration for the subsequent experiments.

---

## Generated Files

The following files were generated during this experiment:

- `results/feature_selection_results.csv`
- `results/feature_importance.csv`
- `results/feature_selection_accuracy.png`