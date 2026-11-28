"""Autonomous candidate selection from complete group-held-out predictions."""
import math
import time

import joblib
import numpy as np

from .experiment_policy import actions, option_keys
from .open_methods import MethodSpace
from .output_recipe import needs_scores
from .task_constraints import permitted
from .task_semantics import declared_semantics


def measured(metric,labels,prediction,probabilities=None):
    if metric.name=='accuracy':
        return float(np.mean(prediction==labels))
    return metric.evaluate(labels,prediction,probabilities,metric.labels if probabilities is not None else None)['score']


def election(metric,evidence,fold_id,caps,allow_vote,*,refit_limit=None):
    """Require cross-fold agreement before increasing the number of fitted components."""
    names=sorted(evidence,key=option_keys(caps,evidence).__getitem__)
    if refit_limit is not None:
        names=[name for name in names if caps[name]['refit_classifier_fits']<=refit_limit]
        if not names:
            raise ValueError('No measured candidate can be refitted with the remaining fits')
    labels=evidence[names[0]]['labels']
    classes=np.asarray(metric.labels)
    base=max(names,key=lambda n:evidence[n]['score'])
    current=evidence[base]
    pred=current['predictions']
    proba=current['probabilities']
    members=[base]
    weights=[1.]
    partitions=[fold_id==i for i in np.unique(fold_id)]
    decisions=[]
    while allow_vote and proba is not None and len(members)<3:
        proposals=[]
        remaining=(refit_limit-sum(caps[n]['refit_classifier_fits'] for n in members)
                   if refit_limit is not None else None)
        for name in names:
            other=evidence[name]['probabilities']
            if name in members or other is None or (remaining is not None and caps[name]['refit_classifier_fits']>remaining):
                continue
            for share in (.25,.5,.75):
                merged=(1-share)*proba+share*other
                predicted=classes[np.argmax(merged,axis=1)]
                gains=[]
                nominations=[]
                for mask in partitions:
                    def delta(include):
                        return measured(metric,labels[include],predicted[include],merged[include])-measured(
                            metric,labels[include],pred[include],proba[include])
                    gains.append(delta(mask))
                    nominations.append(delta(~mask))
                proposals.append((name,share,merged,predicted,np.asarray(gains),np.asarray(nominations)))
        if not proposals:
            break
        votes=np.argmax(np.stack([p[-1] for p in proposals]),axis=0)
        needed=len(partitions)//2+1
        choices=[]
        for i,proposal in enumerate(proposals):
            name,share,matrix,predicted,gains,_=proposal
            support=int(np.sum(votes==i))
            gain=measured(metric,labels,predicted,matrix)-measured(metric,labels,pred,proba)
            if support>=needed and np.sum(gains>0)>=needed and gain>0:
                choices.append((gain,i,support))
        if not choices:
            break
        gain,i,support=max(choices)
        name,share,proba,pred,gains,_=proposals[i]
        members.append(name)
        weights=[(1-share)*w for w in weights]+[share]
        decisions.append(dict(added=name,share=share,pooled_gain=gain,fold_gains=gains.tolist(),
                              leave_one_fold_out_nominations=support))
    scores={str(i):measured(metric,labels[mask],pred[mask],proba[mask] if proba is not None else None)
            for i,mask in enumerate(partitions)}
    return dict(action='stop',members=members,weights=weights,utility=measured(metric,labels,pred,proba),
                reason='Complete grouped out-of-fold feedback and corroborated fusion',evidence=dict(scores=scores,blend_steps=decisions))


def derived_capability(model,task):
    if task.kind!='pair_text' or declared_semantics(task)!='preference':
        return None
    from .preference_analogy import derived_candidate
    candidate=derived_candidate(model)
    if candidate is None:
        return None
    return dict(id=candidate.family,kind=task.kind,input_kind=task.kind,params=candidate.params,
                representation=candidate.params['representation'],route='preference_analogy',estimator='preference_analogy',
                origin='derived_from_fitted_representation',resource='local_frozen_encoder_cpu',
                classifier_fits=1,refit_classifier_fits=1,supports_probabilities=True,swap_label_rule='flips')


def run(task,spec,metric,folds,payloads,profile,static,executor,log,directory,timeout,flash):
    from .autonomous_run import api_accounting, freeze_model, planner_observation
    from .ab_run import sha
    y=task.y_train
    fold_id=np.empty(len(y),int)
    for i,(_,held,_) in enumerate(folds.values()):
        fold_id[held]=i
    generator=MethodSpace(spec,profile,directory)
    completed={}
    history=[]
    decisions=[]
    blocked=set()
    derived={}
    best=None
    best_seen=-math.inf
    stagnation=0
    k=len(folds)
    allow_vote='linear_only' not in spec.get('method_restrictions',())
    while True:
        caps,generation=generator.refresh(history,static)
        if metric.requires_scores or needs_scores(task.spec.get('output_recipe')):
            caps={n:c for n,c in caps.items() if c['supports_probabilities']}
        executor.caps=caps
        spent=executor.accounting()['attempted_classifier_fits']
        remaining=executor.limit-spent
        reserve=sum(caps[n]['refit_classifier_fits'] for n in best['members']) if best else 1
        # The planner sees every training row once in the primary evidence, with row-aligned OOF predictions.
        menu=actions(caps,profile,history,{'primary':completed},metric,['primary'],remaining,blocked)
        available=[a for a in menu if a['action']=='explore' and
                   k*caps[a['members'][0]]['classifier_fits']+max(reserve,caps[a['members'][0]]['refit_classifier_fits'])<=remaining]
        if best is not None:
            unit=np.median([r['training_seconds'] for r in history if r['status']=='completed'])/k
            left=executor.start+executor.wall-time.monotonic()
            if (not available or best['utility']>=1 or (len(completed)>=8 and stagnation>=4)
                    or left < (k+reserve+1)*1.5*unit+10):
                break
        if not available:
            raise ValueError('No candidate fits a complete grouped rotation and final refit')
        selected=available[0]
        source='candidate ranking from task profile and completed OOF evidence'
        if len(completed)>=3 and not any(n in derived.values() for n in completed):
            near=[n for n in completed if n in derived and
                  completed[n]['score']>=max(s['score'] for s in completed.values())-1/math.sqrt(len(y))]
            if near:
                provider=max(near,key=lambda n:completed[n]['score'])
                offer=next((a for a in available if a['members'][0]==derived[provider]),None)
                if offer:
                    selected=offer
                    source='representation of a competitive measured model offered an untried neighbour vote'
        name=selected['members'][0]
        trial=len(history)+1
        decisions.append(dict(trial=trial,candidate=name,source=source,evidence_candidates=len(completed),
                              registry_size=len(caps),registry_sha256=generation['sha256'],fits_before=spent,
                              forecast=selected['evidence']))
        log.write_json('decisions.json',decisions)
        records=[]
        scores=[]
        predicted=np.empty_like(y)
        matrix=np.empty((len(y),len(metric.labels)),dtype=float)
        covered=np.zeros(len(y),int)
        try:
            for j,(fold,(_,held,_)) in enumerate(folds.items()):
                path=directory/f'cv_{trial}_{j}.joblib'
                model,facts=executor.worker(payloads[fold]['path'],name,path,timeout,reserve=reserve)
                observation=planner_observation(joblib.load(path),facts,payloads[fold],metric)
                covered[held]+=1
                predicted[held]=observation['predictions']
                if observation['probabilities'] is None:
                    matrix=None
                elif matrix is not None:
                    matrix[held]=observation['probabilities']
                records.append(dict(fold=fold,held=len(held),artifact_sha256=sha(path),
                    metric=observation['score'],training_metric=facts['train_score'],seconds=float(facts['training_seconds'])))
                scores.append(facts['train_score'])
                if j==k-1:
                    cap=derived_capability(model,task)
                    if cap and permitted(cap,executor.restrictions):
                        static[cap['id']]=cap
                        derived[name]=cap['id']
                path.unlink()
        except RuntimeError as exc:
            if executor.accounting()['unknown_failed_attempts']:
                raise
            blocked.add(name)
            history.append(dict(trial=trial,candidate=name,split_id='primary',status='failed',
                                completed_folds=len(records),error=str(exc)[-500:]))
            log.write_json('history.json',history)
            continue
        if not np.all(covered==1):
            raise ValueError('A candidate is missing genuine out-of-fold predictions')
        value=measured(metric,y,predicted,matrix)
        artifact=directory/f'cv_{trial}_oof.npz'
        arrays=dict(predictions=predicted,fold_id=fold_id)
        if matrix is not None:
            arrays['probabilities']=matrix
        np.savez_compressed(artifact,**arrays)
        completed[name]=dict(labels=y,predictions=predicted,probabilities=matrix,score=value,row_key='complete_group_rotation')
        history.append(dict(trial=trial,candidate=name,status='completed',split_id='primary',primary_metric=metric.name,
                            search_score=value,train_score=float(np.mean(scores)),training_seconds=sum(r['seconds'] for r in records),
                            oof_rows=len(y),coverage_min=int(covered.min()),coverage_max=int(covered.max()),
                            oof_file=artifact.name,oof_sha256=sha(artifact),folds=records))
        best=election(metric,completed,fold_id,caps,allow_vote,
                      refit_limit=executor.limit-executor.accounting()['attempted_classifier_fits'])
        if best['utility']>best_seen+.001:
            best_seen=best['utility']
            stagnation=0
        else:
            stagnation+=1
        log.write_json('history.json',history)
        log.write_json('cv_incumbent.json',best)
    decisions.append(dict(action='stop',choice=best,completed_candidates=len(completed),fits_before=spent))
    log.write_json('decisions.json',decisions)
    log.write_json('cv_election.json',dict(choice=best,capabilities={n:executor.caps[n] for n in best['members']},
                   observed_candidates=len(completed),grouping=next(iter(folds.values()))[2],
                   search_rows=len(y),all_rows_out_of_fold_once=True))
    selection=freeze_model(task,spec,metric,best,executor,directory,log,timeout,component_weights=best['weights'])
    log.write_json('run_outcome.json',dict(status='completed',winner=selection['family'],members=best['members'],
        training_rows=len(y),training_only=True,model_available=True,formal_test_accessed=False,
        wall_seconds=time.monotonic()-executor.start,**executor.accounting(),**api_accounting(flash,log)))
    return 0
