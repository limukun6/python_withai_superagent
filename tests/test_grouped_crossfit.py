import unittest
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.run_pooled_group_study import pool_released_archive
from superagent.crossfit_feedback import election
from superagent.crossfit_groups import development_groups,folds
from superagent.data import TrainingTask, load_training_task
from superagent.metrics import MetricSpec


class GroupFoldTests(unittest.TestCase):
    def test_pooling_preserves_row_order_without_opening_any_test_member(self):
        header = 'headline_A,headline_B,label_pairwise\n'
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'original.zip'
            destination = Path(directory) / 'pooled.zip'
            with zipfile.ZipFile(source, 'w') as archive:
                archive.writestr('README.md', 'Predict which headline won. Report test accuracy.')
                archive.writestr('data/train.csv', header + 'first,second,0\nthird,fourth,1\n')
                archive.writestr('data/val.csv', header + 'fifth,sixth,1\nseventh,eighth,0\n')
                archive.writestr('data/test.csv', 'sentinel')
            read = zipfile.ZipFile.read
            accessed = []

            def observed(archive, member, *args, **kwargs):
                if Path(archive.filename) == source:
                    accessed.append(member)
                    self.assertNotIn('test', member)
                return read(archive, member, *args, **kwargs)

            with patch.object(zipfile.ZipFile, 'read', observed):
                pool_released_archive(source, destination)
            self.assertEqual(set(accessed), {'README.md', 'data/train.csv', 'data/val.csv'})
            pooled = load_training_task(destination)
            self.assertEqual(pooled.X_train[2], ('fifth', 'sixth'))
            np.testing.assert_array_equal(pooled.y_train, [0, 1, 1, 0])

    def test_nested_shared_titles_and_reversed_pairs_never_cross_folds(self):
        rows=[]
        labels=[]
        for i in range(30):
            rows.extend([(f'a{i}',f'b{i}'),(f' B{i} ',f'c{i}'),(f'c{i}',f' B{i} ')])
            labels.extend([i%2,(i+1)%2,i%2])
        task=TrainingTask('pair_text',rows,np.array(labels))
        groups,desc=development_groups(task)
        self.assertEqual(desc['rule'],'shared_text_components')
        self.assertEqual(len(set(groups)),30)
        cover=np.zeros(len(rows))
        parts=folds(task,731)
        self.assertEqual(len(parts),5)
        for fit,held,_ in parts.values():
            self.assertFalse(set(groups[fit])&set(groups[held]))
            cover[held]+=1
        np.testing.assert_array_equal(cover,np.ones(len(rows)))

    def test_declared_entity_and_temporal_protocol(self):
        X=np.array([[str(i//2),str(i%2)] for i in range(60)])
        task=TrainingTask('categorical_tabular',X,np.arange(60)%2,
            {'evaluation_protocol':{'kind':'entity','column':'user'},'input_schema':{'columns':[{'name':'user'},{'name':'x'}]}})
        g,_=development_groups(task)
        for fit,held,_ in folds(task,14).values():
            self.assertTrue(set(g[fit]).isdisjoint(g[held]))
        task.spec['evaluation_protocol']={'kind':'temporal','column':'x'}
        with self.assertRaisesRegex(ValueError,'temporal'):
            folds(task,14)

    def test_fusion_needs_evidence_from_multiple_distinct_folds(self):
        y=np.tile([0,1,1,0],5)
        fid=np.repeat(np.arange(5),4)
        metric=MetricSpec('accuracy',(0,1))
        caps={k:{'params':{'name':k}, 'refit_classifier_fits':1} for k in ('one','two')}
        def row(margin):
            scores=np.column_stack([1-margin,margin])
            predicted=scores.argmax(axis=1)
            return dict(predictions=predicted,probabilities=scores,labels=y,score=float(np.mean(predicted==y)))
        perfect=np.where(y,.95,.05)
        first=perfect.copy()
        second=perfect.copy()
        first[::4]=.51
        second[1::4]=.49
        result=election(metric,{'one':row(first),'two':row(second)},fid,caps,True)
        self.assertEqual(result['utility'],1)
        self.assertEqual(set(result['members']),set(caps))
        self.assertTrue(all(s['leave_one_fold_out_nominations']>=3 for s in result['evidence']['blend_steps']))
        affordable=election(metric,{'one':row(first),'two':row(second)},fid,caps,True,refit_limit=1)
        self.assertEqual(len(affordable['members']),1)
        self.assertLess(affordable['utility'],result['utility'])
        # Both solutions memorise/err on the same rows. A second identical vote offers no improvement.
        memorised=election(metric,{'one':row(first),'two':row(first)},fid,caps,True)
        self.assertEqual(len(memorised['members']),1)
