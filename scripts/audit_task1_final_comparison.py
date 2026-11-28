"""Audit two previously fitted Task1 deliveries on the already-opened final test."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import joblib
import numpy as np
from scipy.stats import binomtest

from scripts.run_task1_profile_screen import load_split, save
from superagent.joint_context import tokens
from superagent.models import _clean_categories


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(values):
    encoded = json.dumps(values.tolist(), separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def metadata(model):
    return dict(class_name=type(model).__name__, parameters=model.params,
                profile_columns=list(map(int, model.profile)), context_columns=list(map(int, model.context)),
                pairs=[list(map(int, pair)) for pair in model.pairs],
                tree_parameters=model.classifier.get_all_params(),
                tree_count=int(model.classifier.tree_count_))


def coverages(train, val, query, columns):
    old, added, future = [tokens(_clean_categories(x[:, columns])) for x in (train, val, query)]
    a, b = Counter(old), Counter(old + added)
    old_counts = np.array([a.get(key, 0) for key in future])
    new_counts = np.array([b.get(key, 0) for key in future])
    return dict(unique_train=len(a), unique_merged=len(b), query_rows=len(query),
                seen_before=int(np.sum(old_counts > 0)), seen_after=int(np.sum(new_counts > 0)),
                newly_covered=int(np.sum((old_counts == 0) & (new_counts > 0))),
                more_examples=int(np.sum(new_counts > old_counts)),
                mean_examples_before=float(old_counts.mean()), mean_examples_after=float(new_counts.mean()))


def run(task, out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    old_path = root / 'runs/task1_context_agent_01/agent_run/agent/selected_model.joblib'
    new_path = root / 'research/task1_final_eval_01/model.joblib'
    manifest_path = new_path.parent / 'manifest.json'
    original_predictions = new_path.parent / 'test_predictions.csv'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert sha(new_path) == manifest['model_sha256'] and sha(original_predictions) == manifest['predictions_sha256']
    protocol = dict(old_model_sha256=sha(old_path), new_model_sha256=sha(new_path),
                    task_sha256=sha(task), runner_sha256=sha(Path(__file__)),
                    new_manifest_sha256=sha(manifest_path), no_new_training=True, api_calls=0,
                    official_test_already_opened=True, purpose='fixed-model paired retrospective audit')
    save(out / 'protocol.json', protocol)
    train, train_y, train_hashes = load_split(task, 'train')
    val, val_y, val_hashes = load_split(task, 'val')
    assert len(train) == 8117 and len(val) == 2030
    with zipfile.ZipFile(task) as archive:
        feature_name, = [name for name in archive.namelist()
                         if not name.startswith('__MACOSX/') and Path(name).name == 'C_test.npy']
        test = np.load(io.BytesIO(archive.read(feature_name)), allow_pickle=True)
    models = {'train_only': joblib.load(old_path)['model'], 'train_plus_val': joblib.load(new_path)['model']}
    predictions = {}
    details = {}
    for name, model in models.items():
        predictions[name] = np.asarray(model.predict(test)).astype(int).reshape(-1)
        assert len(predictions[name]) == len(test)
        details[name] = metadata(model)
    with original_predictions.open(encoding='utf-8-sig', newline='') as stream:
        saved_rows = list(csv.DictReader(stream))
    assert [r['row_id'] for r in saved_rows] == list(map(str, range(len(test))))
    assert np.array_equal(predictions['train_plus_val'], np.array([int(r['prediction']) for r in saved_rows]))
    assert array_sha(predictions['train_plus_val']) == manifest['prediction_values_sha256']
    save(out / 'sealed.json', dict(predictions={name: array_sha(p) for name, p in predictions.items()},
                                  metadata=details, existing_merged_csv_matches=True, test_labels_read=False))
    with zipfile.ZipFile(task) as archive:
        label_name, = [name for name in archive.namelist()
                       if not name.startswith('__MACOSX/') and Path(name).name == 'y_test.npy']
        y = np.load(io.BytesIO(archive.read(label_name)), allow_pickle=False).reshape(-1)
    old_correct = predictions['train_only'] == y
    new_correct = predictions['train_plus_val'] == y
    fixed, broken = int(np.sum(~old_correct & new_correct)), int(np.sum(old_correct & ~new_correct))
    counts = {'train_only': int(old_correct.sum()), 'train_plus_val': int(new_correct.sum())}
    assert fixed - broken == counts['train_plus_val'] - counts['train_only']
    prior = json.loads((new_path.parent / 'test_result.json').read_text(encoding='utf-8'))
    assert counts['train_plus_val'] == prior['correct'] and len(test) == prior['test_rows']
    parameter_diff = {key: dict(before=details['train_only']['tree_parameters'].get(key),
                               after=details['train_plus_val']['tree_parameters'].get(key))
                      for key in set(details['train_only']['tree_parameters']) | set(details['train_plus_val']['tree_parameters'])
                      if details['train_only']['tree_parameters'].get(key) != details['train_plus_val']['tree_parameters'].get(key)}
    same_structure = all(details['train_only'][field] == details['train_plus_val'][field]
                         for field in ('class_name', 'parameters', 'profile_columns', 'context_columns'))
    same_effective_structure = not parameter_diff and all(
        details['train_only'][field] == details['train_plus_val'][field]
        for field in ('class_name', 'profile_columns', 'context_columns', 'pairs', 'tree_count'))
    profile = list(models['train_only'].profile)
    context = list(models['train_only'].context)
    coverage = {name: coverages(train, val, test, cols) for name, cols in
                [('profile', profile), ('context', context), ('full_input', list(range(train.shape[1])))]}
    conditional = {str(col): coverages(train, val, test, profile + [col]) for col in context}
    all_x, all_y = np.concatenate((train, val)), np.concatenate((train_y, val_y))
    bucket = {}
    for key, label in zip(tokens(_clean_categories(all_x)), all_y, strict=True):
        bucket.setdefault(key, set()).add(int(label))
    test_keys = tokens(_clean_categories(test))
    overlap = np.array([key in bucket for key in test_keys])
    observed_train = Counter(tokens(_clean_categories(train[:, profile + [2]])))
    observed_merged = Counter(tokens(_clean_categories(all_x[:, profile + [2]])))
    offered = tokens(_clean_categories(test[:, profile + [2]]))
    old_support = np.array([observed_train.get(key, 0) for key in offered])
    new_support = np.array([observed_merged.get(key, 0) for key in offered])
    groups = dict(new_profile_coupon=(old_support == 0) & (new_support > 0),
                  old_profile_coupon_with_more_rows=(old_support > 0) & (new_support > old_support),
                  profile_coupon_without_more_rows=(new_support == old_support))
    support_outcomes = {}
    for name, mask in groups.items():
        support_outcomes[name] = dict(rows=int(mask.sum()), before_correct=int(old_correct[mask].sum()),
                                     after_correct=int(new_correct[mask].sum()),
                                     fixed=int((~old_correct & new_correct & mask).sum()),
                                     broken=int((old_correct & ~new_correct & mask).sum()))
    result = dict(rows=len(y), correct=counts, accuracy={k: v / len(y) for k, v in counts.items()},
                  fixed=fixed, broken=broken, net=fixed-broken, delta_pp=100*(fixed-broken)/len(y),
                  paired_exact_p=float(binomtest(fixed, fixed+broken).pvalue) if fixed+broken else 1.,
                  same_declared_structure=same_structure, same_effective_structure=same_effective_structure,
                  tree_parameter_changes=parameter_diff,
                  selected_pair_changes=dict(before=details['train_only']['pairs'], after=details['train_plus_val']['pairs']),
                  coverage=coverage, profile_by_context_coverage=conditional,
                  support_outcomes=support_outcomes,
                  exact_input_overlap=dict(rows=int(overlap.sum()),
                      merged_correct=int(new_correct[overlap].sum()), original_correct=int(old_correct[overlap].sum()),
                      rows_with_conflicting_fit_labels=sum(len(bucket[key]) > 1 for key in test_keys if key in bucket)),
                  source_training_members=train_hashes, source_validation_members=val_hashes,
                  test_prediction_class_counts={name: dict(zip(*[a.tolist() for a in np.unique(p, return_counts=True)], strict=True))
                                                for name, p in predictions.items()})
    save(out / 'results.json', result)
    assert sha(old_path) == protocol['old_model_sha256'] and sha(new_path) == protocol['new_model_sha256']
    save(out / 'completion.json', dict(status='complete', fits=0, api_calls=0, course_yuan=0,
                                      seconds=round(time.monotonic()-start, 3), models_unchanged=True,
                                      merged_prediction_reproduced=True, official_test_reopened_for_fixed_audit=True))
    print(json.dumps({key: result[key] for key in ('correct', 'accuracy', 'fixed', 'broken', 'delta_pp',
                                                  'same_effective_structure', 'tree_parameter_changes')}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.task, args.output)
