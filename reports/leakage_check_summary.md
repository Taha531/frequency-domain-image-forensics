# Near-Duplicate Leakage Check

Distance from each evaluation image to its nearest neighbour in the training set, measured in the scaled 41-D feature space the model sees.

| Split | Median NN distance | 10th percentile | Share with NN < 0.5 |
|---|---|---|---|
| Random 80/20 test split | 1.1881 | 0.0000 | **17.7%** |
| Dataset's held-out Test split | 1.5531 | 1.0881 | **0.07%** |

## Reading this

The random split's 10th-percentile distance is 0.0000 - at least a tenth of those 'unseen' test images are effectively identical to something the model trained on. 17.7% of them sit inside the near-duplicate threshold, against 0.07% for the true held-out split.

That is the whole explanation for 0.7998 versus 0.5702. The model was partly being graded on images it had already memorised. Nothing was wrong with the code - the split was wrong.

**Lesson:** split by source, identity, or capture session, never by row. `train_test_split` is only random with respect to rows, and rows are not independent when a dataset is built from repeated identities or video frames.
