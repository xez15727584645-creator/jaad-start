import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def windows(root, split):
    ids = root / "split_ids" / "default" / f"{split}.txt"
    for video in ids.read_text().split():
        tree = ET.parse(root / "annotations" / f"{video}.xml")
        for track in tree.findall("track"):
            if track.get("label") != "pedestrian":
                continue
            boxes = track.findall("box")
            for start in range(0, len(boxes) - 30, 15):
                clip = boxes[start:start + 31]
                first = int(clip[0].get("frame"))
                if any(b.get("outside") == "1" or int(b.get("frame")) != first + i
                       for i, b in enumerate(clip)):
                    continue
                features = []
                for box in clip[:16]:
                    left, top, right, bottom = [
                        float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")
                    ]
                    features.append([(left + right) / 2, bottom, right - left, bottom - top])
                yield np.array(features), clip


def dataset(root, split):
    rows = []
    for history, clip in windows(root, split):
        actions = [b.findtext("attribute[@name='action']") for b in clip[15:]]
        if actions[0] != "standing" or not set(actions) <= {"standing", "walking"}:
            continue
        delta = history[-1] - history[0]
        recent = history[-1] - history[-6]
        rows.append((np.r_[history[-1], delta, recent, abs(delta), abs(recent)],
                     int("walking" in actions[1:])))

    if not rows:
        raise ValueError(f"No eligible windows in {split}")
    print(split, len(rows))
    return tuple(np.array(column) for column in zip(*rows))


def main(root):
    train, valid, test = [dataset(root, s) for s in ("train", "val", "test")]
    x, y = train[:2]
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(1e-6)

    def design(data):
        return np.column_stack([np.ones(len(data)), (data - mean) / scale])

    matrix = design(x)

    def probability(logits):
        return 1 / (1 + np.exp(-logits.clip(-40, 40)))

    prevalence = y.mean()
    if not 0 < prevalence < 1:
        raise ValueError("Training requires both classes")
    print("positive counts", *(int(batch[1].sum()) for batch in (train, valid, test)))
    balance = np.where(y, 0.5 / prevalence, 0.5 / (1 - prevalence))
    weights = np.zeros(matrix.shape[1])
    for _ in range(500):
        residual = probability(matrix @ weights) - y
        weights -= 0.1 * (matrix.T @ (balance * residual) / len(y) + 0.001 * weights)

    def metrics(pred, truth):
        hits = truth[pred].sum()
        return (2 * hits / max(1, pred.sum() + truth.sum()),
                hits / max(1, pred.sum()), hits / max(1, truth.sum()))

    scores = probability(design(valid[0]) @ weights)
    threshold = max(np.arange(0.01, 1, 0.01), key=lambda t: metrics(scores >= t, valid[1])[0])
    print(f"validation threshold {threshold:.2f}")
    for name, pred in [("always positive", np.ones(len(test[1]), dtype=bool)),
                       ("logistic", probability(design(test[0]) @ weights) >= threshold)]:
        f1, precision, recall = metrics(pred, test[1])
        print(f"{name} test F1 {f1:.3f} precision {precision:.3f} recall {recall:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="JAAD dataset directory")
    main(parser.parse_args().root)
