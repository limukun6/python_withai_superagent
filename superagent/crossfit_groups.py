"""Leakage-aware grouping and complete out-of-fold partitions for pooled development."""
import hashlib

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .splits import _declared_column, sample_groups


def development_groups(task):
    protocol = task.spec.get('evaluation_protocol') or {}
    kind = protocol.get('kind', 'grouped_stratified')
    if kind == 'entity':
        keys = _declared_column(task, protocol.get('column') or protocol.get('entity_column'))
        return np.asarray([str(k) for k in keys]), {'rule':'declared_entity'}
    if kind != 'grouped_stratified':
        raise ValueError('Complete random group cross-validation is inappropriate for '+str(kind))
    if task.kind == 'categorical_tabular' and 200 <= len(task.y_train) and task.X_train.shape[1] <= 40:
        from .models import _clean_categories
        from .profile_history import discover_columns, profile_keys
        data = _clean_categories(task.X_train)
        columns = discover_columns(data)
        if columns:
            group = np.asarray([hashlib.sha256(repr(k).encode()).hexdigest() for k in profile_keys(data,columns)])
            return group, {'rule':'recurring_feature_profile','column_indices':list(map(int,columns))}
    return sample_groups(task,'shared_text'), {'rule':'shared_text_components' if task.kind=='pair_text' else 'identical_feature_rows'}


def folds(task, seed):
    labels=np.asarray(task.y_train)
    groups,description=development_groups(task)
    classes=set(labels.tolist())
    limit=min(5,*(len(set(groups[labels==c])) for c in classes))
    if len(classes)<2 or limit<2:
        raise ValueError('At least two independent groups per class are required')
    for count in range(limit,1,-1):
        splitter=StratifiedGroupKFold(count,shuffle=True,random_state=seed)
        splits=list(splitter.split(np.zeros(len(labels)),labels,groups))
        if any(set(labels[fit])!=classes or set(labels[held])!=classes for fit,held in splits):
            continue
        covers=np.zeros(len(labels),int)
        result={}
        for i,(fit,held) in enumerate(splits):
            if set(groups[fit]) & set(groups[held]) or len(fit)+len(held)!=len(labels):
                raise ValueError('Group overlap in a cross-fit partition')
            covers[held]+=1
            name='primary' if i==0 else 'confirmation_'+str(i)
            result[name]=(fit,held,dict(**description,fold_count=count,total_groups=len(set(groups)),
                held_groups=len(set(groups[held])),shared_groups=0,fold=i))
        if not np.all(covers==1):
            raise ValueError('Every row must be held out once per candidate')
        return result
    raise ValueError('No complete independent grouped folds preserve every class')
