"""Split labeled entities and record the IDs used in each partition."""

import csv
import random
from collections import defaultdict
from pathlib import Path


def split_entities(labels, *, seed, val_ratio, test_ratio):
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio + test_ratio < 1):
        raise ValueError('Validation and test ratios must be positive and sum to less than 1.')

    groups = defaultdict(list)
    for idx, values in labels.items():
        groups[max(values)].append(idx)
    rng = random.Random(seed)
    train, val, test = [], [], []
    for level in sorted(groups):
        indices = groups[level]
        rng.shuffle(indices)
        size = len(indices)
        if size < 3:
            train.extend(indices)
            continue
        n_test = min(size - 2, max(1, round(size * test_ratio)))
        n_val = min(size - n_test - 1, max(1, round(size * val_ratio)))
        test.extend(indices[:n_test])
        val.extend(indices[n_test:n_test + n_val])
        train.extend(indices[n_test + n_val:])

    if not all((train, val, test)):
        raise ValueError('Need enough labeled entities for train, validation, and test partitions.')
    return {'train': train, 'validation': val, 'test': test}


def export_partitions(out_dir, partitions, labels, ids, label_names):
    path = Path(out_dir) / 'splits.csv'
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['entity_id', 'split', *label_names])
        for split, indices in partitions.items():
            writer.writerows((ids[idx], split, *labels[idx]) for idx in sorted(indices))
