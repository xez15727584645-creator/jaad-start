# Predicting pedestrian starts on JAAD

Given a pedestrian annotated as standing now, will any of the next 15 frames be labelled walking? The current action is required to select candidates. Future actions supply labels only. Windows with missing or ambiguous target actions are excluded.

A class-balanced logistic regression uses box geometry, signed changes over 15 and 5 frames and their absolute values. The validation set selects the threshold maximizing positive-class F1. Scores are uncalibrated.

Only 11 validation windows contain starts. On test, nearly four out of five alerts are false positives. Inspect camera motion and box jitter before adding model capacity. The positive counts below follow train, validation and test order.

## Reproduce

Use Python 3.10+ and a local JAAD copy with `annotations/video_*.xml` and `split_ids/default/{train,val,test}.txt`. See the [JAAD project](https://github.com/ykotseruba/JAAD). No video decoding is needed.

```sh
python -m pip install numpy
python benchmark.py /path/to/JAAD
```

## Local benchmark

```text
train 600
val 64
test 379
positive counts 78 11 55
validation threshold 0.51
always positive test F1 0.253 precision 0.145 recall 1.000
logistic test F1 0.297 precision 0.213 recall 0.491
```

The default video lists separate training, validation and test data. Standardization uses training statistics. Each track contributes consecutive 31-frame windows at stride 15, skipping outside boxes and frame gaps. Occluded boxes are included. Overlapping windows are correlated and longer tracks contribute more samples. Results measure performance with annotated boxes under this sampling protocol.
