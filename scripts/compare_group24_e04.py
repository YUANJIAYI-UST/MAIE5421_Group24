"""Check independent E04 inference against the frozen E03 per-image exports."""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path


REFERENCE = Path('reports/group24_b03_b04_e03_20261118')
TOLERANCE = 0.0001  # Absolute metric units, or 0.01 percentage point.
SUBSETS = {'all': 4428, 'seen': 2935, 'heldout': 1493}
COUNTS = ('tp', 'fp', 'fn', 'tn')
METRICS = ('foreground_iou', 'region_f1', 'boundary_iou', 'background_fpr')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_export(folder):
    with (folder / 'per_image.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == SUBSETS['all'] and len({r['id'] for r in rows}) == len(rows),
            f'Incorrect test coverage: {folder}')
    for row in rows:
        require(row['subset'] in {'seen', 'heldout'} and row['images'] == row['boundary_images'] == '1',
                f'Missing per-image scores: {row["id"]}')
        for key in COUNTS:
            row[key] = int(row[key])
        row['boundary_iou'] = float(row['boundary_iou'])
        row['hits'] = ast.literal_eval(row['hits'])
        row['total'] = ast.literal_eval(row['total'])
        require(len(row['hits']) == len(row['total']) == 12 and
                all(0 <= hits <= total for hits, total in zip(row['hits'], row['total'])),
                f'Invalid category counts: {row["id"]}')
    return json.loads((folder / 'result.json').read_bytes()), rows


def verify_aggregate(result, rows, name):
    require(result['complete'] is True, f'Incomplete {name} evaluation')
    for subset, expected_count in SUBSETS.items():
        pool = rows if subset == 'all' else [r for r in rows if r['subset'] == subset]
        score = result['scores'][subset]
        require(len(pool) == score['images'] == score['boundary_images'] == expected_count,
                f'Incorrect {name}/{subset} coverage')
        tp, fp, fn, tn = [sum(row[k] for row in pool) for k in COUNTS]
        require([score[k] for k in COUNTS] == [tp, fp, fn, tn], f'{name}/{subset} count mismatch')
        values = (tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn),
                  math.fsum(r['boundary_iou'] for r in pool) / expected_count, fp / (fp + tn))
        for metric, value in zip(METRICS, values):
            require(math.isclose(score[metric], value, rel_tol=0.0, abs_tol=1e-12),
                    f'{name}/{subset} cannot recompute {metric}')
        for index in range(1, 12):
            label = result['category_recall'][subset][str(index)]
            hits, total = (sum(row[k][index] for row in pool) for k in ('hits', 'total'))
            require((label['hits'], label['total'], label['recall']) ==
                    (hits, total, hits / total if total else None),
                    f'{name}/{subset} cannot recompute class {index} recall')


def compare(model, evidence):
    ref_path = REFERENCE / f'E03_{model}'
    ref, original_rows = read_export(ref_path)
    actual, actual_rows = read_export(evidence / 'evaluation')
    old_id, new_id = ref['identity'], actual['identity']
    fields = ('checkpoint_sha256', 'manifests', 'ablation', 'epoch', 'threshold', 'precision',
              'boundary_backend', 'opencv')
    require(new_id['device'] == 'cpu' and new_id['gpu'] is None, 'Expected CPU inference')
    require(new_id['ablation'] == model and all(new_id[k] == old_id[k] for k in fields),
            'Checkpoint, selected epoch, input data, or evaluation settings changed')
    verify_aggregate(ref, original_rows, 'original')
    verify_aggregate(actual, actual_rows, 'reproduced')

    changed_counts = changed_hits = 0
    max_boundary_delta = 0.0
    for old, new in zip(original_rows, actual_rows, strict=True):
        require((old['id'], old['subset'], old['total'], old['tp'] + old['fn'], old['fp'] + old['tn']) ==
                (new['id'], new['subset'], new['total'], new['tp'] + new['fn'], new['fp'] + new['tn']),
                f'Data membership or pixel denominator mismatch: {old["id"]}')
        changed_counts += any(old[k] != new[k] for k in COUNTS)
        changed_hits += old['hits'] != new['hits']
        max_boundary_delta = max(max_boundary_delta, abs(old['boundary_iou'] - new['boundary_iou']))

    comparison = []
    for subset in SUBSETS:
        scores_a, scores_b = ref['scores'][subset], actual['scores'][subset]
        recall_a, recall_b = ref['category_recall'][subset], actual['category_recall'][subset]
        values = [(k, '', '', scores_a[k], scores_b[k]) for k in METRICS]
        for category, label in recall_a.items():
            other = recall_b[category]
            require((label['class_name'], label['total']) == (other['class_name'], other['total']),
                    f'Class denominator mismatch: {subset}/{category}')
            values.append(('category_recall', category, label['class_name'], label['recall'], other['recall']))
        for metric, category, label, old, new in values:
            delta = None if old is None or new is None else new - old
            passed = (old is None and new is None) if delta is None else abs(delta) <= TOLERANCE
            comparison.append({'model': model, 'subset': subset, 'metric': metric, 'category': category,
                               'class_name': label, 'original_gpu': old, 'independent_cpu': new,
                               'delta_percentage_points': None if delta is None else 100 * delta,
                               'within_tolerance': passed})

    summary = {'model': model, 'passed': all(row['within_tolerance'] for row in comparison),
               'images': SUBSETS, 'score_tolerance_percentage_points': 100 * TOLERANCE,
               'original_identity': old_id, 'independent_identity': new_id,
               'reference_result_sha256': hashlib.sha256((ref_path / 'result.json').read_bytes()).hexdigest(),
               'images_with_changed_v1_confusion_counts': changed_counts,
               'images_with_changed_v2_hits': changed_hits,
               'max_per_image_boundary_delta_percentage_points': 100 * max_boundary_delta,
               'max_aggregate_delta_percentage_points': max(abs(row['delta_percentage_points'])
                    for row in comparison if row['delta_percentage_points'] is not None),
               'comparisons': len(comparison)}
    with (evidence / 'comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    (evidence / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith('identity')}, indent=2))
    return summary['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('A', 'D'), required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.model, args.evidence) else 1)
