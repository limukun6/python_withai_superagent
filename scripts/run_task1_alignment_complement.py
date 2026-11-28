"""Compare fixed equal-cost mixtures of the two existing categorical tree structures."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def digest(value):
    return hashlib.sha256(value).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_train(task):
    arrays, members = [], {}
    with zipfile.ZipFile(task) as archive:
        for basename in ('C_train.npy', 'y_train.npy'):
            name, = [n for n in archive.namelist() if not n.startswith('__MACOSX/') and Path(n).name == basename]
            raw = archive.read(name)
            arrays.append(np.load(io.BytesIO(raw), allow_pickle=basename.startswith('C_')))
            members[name] = digest(raw)
    return arrays[0], arrays[1].reshape(-1), members


def statistics(probability, reference, y):
    correct, base = (probability > .5) == y, (reference > .5) == y
    return dict(correct=int(correct.sum()), accuracy=float(correct.mean()),
                fixed=int((correct & ~base).sum()), broken=int((~correct & base).sum()),
                delta_pp=float(100 * (correct.mean() - base.mean())),
                prediction_sha256=digest((probability > .5).astype('uint8').tobytes()),
                probability_sha256=digest(probability.astype('<f8').tobytes()))


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    implementation = args.implementation.resolve()
    sys.path.insert(0, str(implementation))
    from superagent.attribute_alignment import AttributeAlignmentTree
    from superagent.compute_resources import cpu_threads
    from superagent.joint_context import ContextTokenTree
    from superagent.splits import sample_groups

    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=implementation, text=True).strip()
    subprocess.run(['git', 'diff', '--quiet', '--', 'superagent'], cwd=implementation, check=True)
    module = Path(sys.modules[ContextTokenTree.__module__].__file__).resolve()
    assert module.is_relative_to(implementation)
    x, y, members = load_train(args.task)
    assert len(y) == 8117 and set(np.unique(y)) == {0, 1}
    groups = sample_groups(SimpleNamespace(X_train=x, kind='categorical_tabular'))
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=112828).split(x, y, groups))
    root = Path(__file__).resolve().parents[1]
    files = [Path(__file__), root / 'docs/batches/TASK1_ALIGNMENT_COMPLEMENT_PLAN_20261128_zh.md']
    files += [implementation / 'superagent' / name for name in
              ('attribute_alignment.py', 'joint_context.py', 'field_interactions.py',
               'models.py', 'profile_history.py', 'splits.py', 'compute_resources.py')]
    save(out / 'protocol.json', dict(implementation_commit=source, sources={f.name: digest(f.read_bytes()) for f in files},
         training_members=members, rows=len(y), seed=112828, classifier_screen_cap=12, confirmation_cap=8,
         cpu_threads=cpu_threads(6), source_files_are_from_shared_implementation=True,
         held_sha=[digest(held.astype('<i8').tobytes()) for _, held in folds],
         original_validation_opened=False, official_test_opened=False, api_calls=0))
    fits = completed = route_estimates = 0
    promoted = False
    rows = []
    try:
        for fold, (train, held) in enumerate(folds):
            if fold >= 3 and not promoted:
                break
            assert not set(groups[train]) & set(groups[held])
            probabilities = {}
            fit_records = []
            for name, constructor, seed in [('a42', ContextTokenTree, 42), ('b42', AttributeAlignmentTree, 42),
                                            ('b13291', AttributeAlignmentTree, 13291),
                                            ('b94723', AttributeAlignmentTree, 94723)]:
                fits += 1
                save(out / 'last_attempt.json', dict(fold=fold, model=name, classifier_admissions=fits))
                tick = time.monotonic()
                model = constructor(dict(pair_limit=3, tree_params=dict(depth=6, l2_leaf_reg=3.,
                                                                        iterations=600, random_seed=seed)))
                model.fit(x[train], y[train])
                completed += 1
                assert list(model.classes_) == [0, 1]
                probabilities[name] = model.predict_proba(x[held])[:, 1]
                assert np.isfinite(probabilities[name]).all()
                details = getattr(model, 'audit_', {})
                route_estimates += details.get('supervised_route_estimations', 0)
                fit_records.append(dict(model=name, seconds=round(time.monotonic()-tick, 3), route_audit=details))
            probabilities['b3'] = (probabilities['b42'] + probabilities['b13291'] + probabilities['b94723']) / 3
            probabilities['mixed3'] = (probabilities['a42'] + probabilities['b13291'] + probabilities['b94723']) / 3
            probabilities['mixed4'] = (probabilities['a42'] + probabilities['b3']) / 2
            ref = probabilities['b3']
            methods = {name: statistics(p, ref, y[held]) for name, p in probabilities.items()}
            ac = (probabilities['a42'] > .5) == y[held]
            bc = (ref > .5) == y[held]
            row = dict(fold=fold, held=len(held), methods=methods, fit_records=fit_records,
                       overlap=dict(both_correct=int((ac & bc).sum()), both_wrong=int((~ac & ~bc).sum()),
                                    a_only_correct=int((ac & ~bc).sum()), b_only_correct=int((~ac & bc).sum())))
            rows.append(row)
            save(out / 'results.json', rows)
            print(fold, {name: methods[name]['correct'] for name in ('a42', 'b42', 'b3', 'mixed3', 'mixed4')}, flush=True)
            if fold == 2:
                gains = [r['methods']['mixed3']['delta_pp'] for r in rows]
                net_vs_a = sum(r['methods']['mixed3']['correct'] - r['methods']['a42']['correct'] for r in rows)
                promoted = bool(np.mean(gains) >= .5 and sum(v > 0 for v in gains) >= 2 and min(gains) >= -.5 and net_vs_a > 0)
                save(out / 'screen.json', dict(promoted=promoted, mean_pp_vs_b3=float(np.mean(gains)), net_vs_a=net_vs_a))
        net = [r['methods']['mixed3']['fixed'] - r['methods']['mixed3']['broken'] for r in rows]
        confirmed = promoted and sum(net[3:]) > 0 and 100 * sum(net) / sum(r['held'] for r in rows) >= .5
        save(out / 'completion.json', dict(status='complete', classifier_fits=completed, classifier_admissions=fits,
             supervised_route_estimations=route_estimates, confirmed=confirmed, seconds=round(time.monotonic()-start, 3),
             api_calls=0, course_yuan=0, original_validation_opened=False, official_test_opened=False))
    except Exception as exc:
        save(out / 'completion.json', dict(status='failed', classifier_admissions=fits, classifier_completed=completed,
                                          error=repr(exc), api_calls=0, official_test_opened=False))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--implementation', type=Path, required=True)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
