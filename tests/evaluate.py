"""Score the held-out entities using the exported predictions."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from project_paths import RESULTS_DIR

LEVELS = (0, 1, 2)
TASKS = {
    'person': ('person_id', {name: f'pred_{name}_level' for name in ('drug', 'explosive', 'terror')}),
    'outlet': ('outlet_id', {name: f'pred_{name}_level' for name in ('drug', 'explosive', 'terror')}),
    'link': ('link_id', {'overall': 'pred_level'}),
}


def read_by_id(path, id_column):
    with path.open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    indexed = {row[id_column]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate IDs in {path}')
    return indexed


def metrics(expected, predicted):
    observed = Counter(expected)
    matrix = Counter(zip(expected, predicted))
    guesses = Counter(predicted)
    f1 = {label: 2 * matrix[label, label] / (observed[label] + guesses[label])
          if observed[label] + guesses[label] else 0.0 for label in LEVELS}
    return {
        'accuracy': sum(matrix[label, label] for label in LEVELS) / len(expected),
        'macro_f1': sum(f1.values()) / len(LEVELS),
        'class_support': dict(sorted(observed.items())),
        'f1_by_level': f1,
        'confusion_matrix': [[matrix[actual, pred] for pred in LEVELS] for actual in LEVELS],
    }


def evaluate_task(results, task):
    folder = results / task
    id_column, pred_columns = TASKS[task]
    assignments = read_by_id(folder / 'splits.csv', 'entity_id')
    scores = read_by_id(folder / f'{task}_scores.csv', id_column)
    if not assignments.keys() <= scores.keys():
        raise ValueError(f'Missing predictions for {task} IDs recorded in splits.csv')
    counts = Counter(row['split'] for row in assignments.values())
    if counts.keys() != {'train', 'validation', 'test'}:
        raise ValueError(f'Invalid {task} partitions')
    train_ids = [key for key, row in assignments.items() if row['split'] == 'train']
    test_ids = [key for key, row in assignments.items() if row['split'] == 'test']

    report = {'partitions': dict(counts), 'metrics': {}}
    for label, pred_column in pred_columns.items():
        expected = [int(assignments[key][label]) for key in test_ids]
        predictions = [int(scores[key][pred_column]) for key in test_ids]
        if any(value not in LEVELS for value in (*expected, *predictions)):
            raise ValueError(f'Invalid class in {task}/{label}')
        majority = Counter(int(assignments[key][label]) for key in train_ids).most_common(1)[0][0]
        report['metrics'][label] = metrics(expected, predictions)
        report['metrics'][label]['majority_baseline'] = metrics(expected, [majority] * len(expected))
    (folder / 'test_metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    report = {task: evaluate_task(args.results, task) for task in TASKS}
    for task, output in report.items():
        print(f'{task}: {output["partitions"]["test"]} test entities')
        for label, values in output['metrics'].items():
            print(f'  {label}: accuracy={values["accuracy"]:.4f}, macro_f1={values["macro_f1"]:.4f}')


if __name__ == '__main__':
    main()
