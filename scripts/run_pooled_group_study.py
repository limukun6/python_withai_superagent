"""Prepare two matched nested development comparisons from isolated labelled packets."""
import argparse
import csv
from datetime import datetime,timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import joblib
import numpy as np

from scripts.unified_released_study import ROOT, make_zip, read, require, save
from superagent.crossfit_groups import development_groups,folds
from superagent.data import TrainingTask, load_training_task, load_development_task
from superagent.first_delivery import digest
from superagent.splits import take

PLAN=ROOT/'research/pooled_group_cv_1128/protocol.json'
TASKS=('a','b')
ARMS=('end_only','every_round','full_pool')


def packet(path,task,ids,description,training):
    key='train' if training else 'test'
    if task.kind=='categorical_tabular':
        def array(data):
            stream=io.BytesIO()
            np.save(stream,data,allow_pickle=False)
            return stream.getvalue()
        entries=[('C_'+key+'.npy',array(np.asarray(take(task.X_train,ids),dtype=str)))]
        if training:
            entries.append(('y_train.npy',array(task.y_train[ids])))
    elif task.kind=='pair_text':
        stream=io.StringIO(newline='')
        writer=csv.writer(stream)
        writer.writerow(['headline_A','headline_B']+(['label_pairwise'] if training else []))
        for i in ids:
            writer.writerow([*task.X_train[i]]+([task.y_train[i]] if training else []))
        entries=[(key+'.csv',stream.getvalue().encode())]
    else:
        raise ValueError('The released-task experiment adapter does not recognize this packet')
    if training:
        entries.append(('README.md',description))
    make_zip(path,entries)


def pool_released_archive(source, destination):
    """Build a training input from the two released layouts, opening only allowlisted members."""
    tables = ('C_train.npy', 'y_train.npy', 'C_val.npy', 'y_val.npy')
    pairs = ('train.csv', 'val.csv')
    with zipfile.ZipFile(source) as archive:
        members = {}
        for member in archive.namelist():
            path = Path(member)
            if '__MACOSX' not in path.parts and not member.endswith('/'):
                members.setdefault(path.name.casefold(), []).append(member)
        require('manifest.json' not in members, 'This packer supports the two released layouts with README declarations')
        layouts = [layout for layout in (tables, pairs) if all(n.casefold() in members for n in layout)]
        require(len(layouts) == 1, 'Expected one complete released train and validation layout')
        entries = []
        for name in (*layouts[0], 'README.md'):
            paths = members.get(name.casefold(), [])
            require(len(paths) == 1, 'Missing or ambiguous development member ' + name)
            entries.append((name, archive.read(paths[0])))
    with tempfile.TemporaryDirectory() as directory:
        isolated = Path(directory) / 'development.zip'
        make_zip(isolated, entries)
        data = load_development_task(isolated)
        require(data.X_val is not None and len(data.y_val) > 0, 'Designated validation is missing')
        features = (data.X_train + data.X_val if isinstance(data.X_train, list)
                    else np.concatenate([data.X_train, data.X_val]))
        labels = np.concatenate([data.y_train, data.y_val])
        pooled = TrainingTask(data.kind, features, labels, data.spec)
        destination.parent.mkdir(parents=True, exist_ok=True)
        packet(destination, pooled, np.arange(len(labels)), dict(entries)['README.md'], True)
    print(json.dumps(dict(opened_members=[name for name, _ in entries], training_rows=len(data.y_train),
                          validation_rows=len(data.y_val), pooled_rows=len(labels), packet=digest(destination))), flush=True)


def prepare(out,previous):
    require(not (out/'prepared.json').exists(),'Use a fresh output directory')
    evidence=read(ROOT/'research/unified_environment_freeze_1128/training_scope_comparison.json')
    results={}
    for case in TASKS:
        root=out/case
        root.mkdir(parents=True)
        first=previous/case/'training.zip'
        extra=previous/'matched/augmented'/case/'additional_development.zip'
        old=read(previous/'inputs.json')['packets'][case]
        ref=evidence['scopes']['Task1' if case=='a' else 'Task2']
        require(digest(first)==old['training'] and digest(extra)==ref['additional_packet'],'Source packet changed')
        with zipfile.ZipFile(first) as z:
            [doc]=[n for n in z.namelist() if Path(n).name.lower()=='readme.md']
            description=z.read(doc)
        t,v=[load_training_task(f,read_declarations=True) for f in (first,extra)]
        require(t.kind==v.kind,'Training and additional development differ in modality')
        x=t.X_train+v.X_train if isinstance(t.X_train,list) else np.concatenate([t.X_train,v.X_train])
        task=TrainingTask(t.kind,x,np.concatenate([t.y_train,v.y_train]),t.spec)
        fit,held,meta=folds(task,48119031)['primary']
        groups,rule=development_groups(task)
        require(not set(groups[fit])&set(groups[held]),'Outer groups overlap')
        origins=np.arange(len(task.y_train))>=len(t.y_train)
        only=fit[~origins[fit]]
        stages={'end_only':only,'every_round':fit,'full_pool':np.arange(len(origins))}
        for arm,ids in stages.items():
            folder=root/arm
            folder.mkdir()
            packet(folder/'training.zip',task,ids,description,True)
            joblib.dump(origins[ids],folder/'row_origins.joblib')
            require(np.array_equal(load_training_task(folder/'training.zip').y_train,task.y_train[ids]),'Incorrect packet ordering')
        packet(root/'outer_features.zip',task,held,description,False)
        packet(root/'probe.zip',task,np.linspace(0,len(origins)-1,min(32,len(origins)),dtype=int),description,False)
        joblib.dump(dict(y=task.y_train[held],groups=groups[held]),root/'outer_answers.joblib')
        results[case]=dict(original=len(t.y_train),added=len(v.y_train),pooled=len(origins),source_packets=[digest(first),digest(extra)],
            grouping=rule,outer_rows=len(held),outer_groups=meta['held_groups'],total_groups=meta['total_groups'],
            outer_training_rows=len(fit),outer_original=int((~origins[held]).sum()),outer_added=int(origins[held].sum()),
            shared_groups=0,outer_answer_digest=digest(root/'outer_answers.joblib'),outer_features=digest(root/'outer_features.zip'),
            inputs={arm:dict(rows=len(ids),added=int(origins[ids].sum()),sha256=digest(root/arm/'training.zip'),
                              origins=digest(root/arm/'row_origins.joblib')) for arm,ids in stages.items()})
    save(out/'prepared.json',dict(protocol=digest(PLAN),cases=results,official_test_access=False,h2_access=False))
    print(json.dumps(results),flush=True)


def settings(out,case,arm,ledger,weights,bank,runtime):
    study=out/case
    environment={k:v for k,v in os.environ.items() if not k.startswith(('SUPERAGENT_','AB_B1_','UNIFIED_RAW_','POOLED_CV_'))}
    forbidden=[out.parent/'unified-environment-freeze-1128/matched/official_test',Path.home()/'Downloads/Final_Project_export',
               *(out/t/'outer_answers.joblib' for t in TASKS),
               *(out/t/n/'training.zip' for t in TASKS for n in ARMS if (t,n)!=(case,arm))]
    environment.update(PYTHONPATH=os.pathsep.join(map(str,(ROOT/'scripts/pooled_cv_guard',ROOT,runtime))),
        AB_B1_OFFLINE='1',AB_B1_FIT_LOG=str(ledger),POOLED_CV_FORBIDDEN=json.dumps([str(x.resolve()) for x in forbidden]),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',SUPERAGENT_OFFLINE='1',SUPERAGENT_WEIGHTS_DIR=str(weights),
        SUPERAGENT_PAIRED_FEATURE_CACHE=str(bank),TOKENIZERS_PARALLELISM='false',
        OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
    return environment


def command(arguments,environment,log,timeout):
    with log.open('x',encoding='utf-8') as stream:
        result=subprocess.run([sys.executable,'-m',*map(str,arguments)],env=environment,cwd=ROOT,
                              stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    require(result.returncode==0,'Command failed. See '+str(log))


def observed_fits(path):
    return len(path.read_text().splitlines()) if path.is_file() else 0


def run_stage(arguments, environment, log, timeout, receipt):
    """Resume only a stage with a recorded result. Preserve interrupted attempts."""
    if receipt.is_file():
        return
    if log.exists():
        raise RuntimeError(f'An interrupted stage needs diagnosis. Its original log is {log}')
    command(arguments, environment, log, timeout)
    require(receipt.is_file(), 'Stage completed without its receipt: ' + str(receipt))


def refit_locked(source,pooled,destination):
    import shutil,time
    from superagent.ab_run import Executor,sources
    from superagent.autonomous_run import freeze_model,installed_methods
    from superagent.contracts import TaskSpec
    from superagent.events import RunLogger
    from superagent.external_assets import activate_resource_directory
    from superagent.metrics import MetricSpec
    activate_resource_directory(os.environ['SUPERAGENT_WEIGHTS_DIR'])
    native=source/'agent'
    previous=read(native/'final_selection.json')
    choice=read(native/'cv_election.json')
    require(previous['refit'] and choice['choice']['members']==(previous['ensemble_components'] or [previous['single_candidate']]),
            'Control recipe is not the result of the frozen search')
    lock=read(source.parent/'election_before_refit.json')
    require(lock['election']==digest(native/'cv_election.json') and lock['registry']==digest(native/'candidate_registry.json') and
            lock['decision']==digest(native/'decisions.json'),'Unmatched refit election')
    task=load_training_task(pooled,read_declarations=True)
    spec=TaskSpec.from_task(task).record()
    metric=MetricSpec.for_task(task)
    target=destination/'agent'
    target.mkdir(parents=True)
    shutil.copy2(native/'candidate_registry.json',target/'candidate_registry.json')
    log=RunLogger(target)
    caps=choice['capabilities']
    budget=sum(c['refit_classifier_fits'] for c in caps.values())
    exe=Executor(target,caps,metric,time.monotonic(),1200,300,budget,log,restrictions=spec.get('method_restrictions',()))
    with installed_methods():
        model=freeze_model(task,spec,metric,choice['choice'],exe,target,log,300,component_weights=choice['choice']['weights'])
    log.write_json('run_manifest.json',dict(source_files=sources(),election_sha256=lock['election'],fixed_refit=True))
    log.write_json('run_outcome.json',dict(status='completed',model_sha256=model['model_sha256'],training_rows=len(task.y_train),
                   **exe.accounting(),training_only=True,formal_test_accessed=False,new_api_requests=0))


def run_arm(args,case,arm):
    from scripts.run_planner_self_review import source_identity
    out=args.out
    info=read(out/'prepared.json')
    require(info['protocol']==digest(PLAN),'Changed study protocol')
    record=info['cases'][case]
    parent=out/case
    folder=parent/arm
    if (folder/'sealed.json').exists():
        seal=read(folder/'sealed.json')
        require(seal['source']==source_identity(ROOT) and digest(folder/'reload/predictions.csv')==seal['predictions'],'Existing seal differs')
        return
    limits=read(PLAN)['budget']
    training=folder/'training.zip'
    require(digest(training)==record['inputs'][arm]['sha256'],'Training packet changed')
    log=folder/'worker_fits.jsonl'
    params=settings(out,case,arm,log,args.weights,args.bank,args.runtime)
    run=folder/'run'
    launch=folder/'launch.json'
    started=read(launch)['started'] if launch.is_file() else datetime.now(timezone.utc).isoformat()
    save(launch,dict(source=source_identity(ROOT),packet=digest(training),started=started,
         fit_limit=limits['max_actual_fits_per_search_including_refit'],time_limit=limits['wall_seconds_per_path'],model_hint=None,
         policy='grouped-crossfit',seed=18643,explicit_network_denial=True,model_api_budget=0))
    base=run/'agent'
    run_stage(['unified_agent','train',training,'--run-dir',run,'--weights-dir',args.weights,'--fit-limit',limits['max_actual_fits_per_search_including_refit'],
             '--time-limit',limits['wall_seconds_per_path'],'--feedback-reflection','grouped-crossfit','--task-interpretation','fallback'],
             params,folder/'training.log',limits['wall_seconds_per_path']+60,base/'run_outcome.json')
    status=read(base/'run_outcome.json')
    require(status['status']=='completed' and status['new_api_requests']==0 and
            observed_fits(log)==status['attempted_classifier_fits'] and not status['unknown_failed_attempts']
            and status['training_rows']==record['inputs'][arm]['rows'],'Incomplete or unaccounted candidate search')
    original_fits=observed_fits(log)
    save(folder/'election_before_refit.json',dict(election=digest(base/'cv_election.json'),decision=digest(base/'decisions.json'),
         registry=digest(base/'candidate_registry.json'),physical_fits=original_fits))
    if arm=='end_only':
        recipient=folder/'final_refit'
        ledger=folder/'refit_fits.jsonl'
        params=settings(out,case,'every_round',ledger,args.weights,args.bank,args.runtime)
        full=parent/'every_round/training.zip'
        run_stage(['scripts.run_pooled_group_study','refit','--source',run,'--training',full,'--destination',recipient],
                params,folder/'fixed_refit.log',1300,recipient/'agent/run_outcome.json')
        status_refit=read(recipient/'agent/run_outcome.json')
        require(status_refit['status']=='completed' and status_refit['attempted_classifier_fits']==observed_fits(ledger) and
                status_refit['training_rows']==record['outer_training_rows'],'Incorrect control refit')
    else:
        recipient=run
        ledger=None
    actual=read(recipient/'agent/final_selection.json')
    require(actual['refit'] and actual['model_sha256']==digest(recipient/'agent'/actual['model_file']),'Final artifact mismatch')
    query=parent/('probe.zip' if arm=='full_pool' else 'outer_features.zip')
    expected=32 if arm=='full_pool' else record['outer_rows']
    if arm!='full_pool':
        require(digest(query)==record['outer_features'],'Outer input mismatch')
    disabled=folder/'unexpected_predict_fits.jsonl'
    params=settings(out,case,arm,disabled,args.weights,args.bank,args.runtime)
    params.pop('SUPERAGENT_PAIRED_FEATURE_CACHE',None)
    for stage in ('predict','reload'):
        destination=folder/stage
        destination.mkdir(exist_ok=True)
        output=destination/'predictions.csv'
        receipt=destination/'prediction_manifest.json'
        run_stage(['unified_agent','predict',query,'--weights-dir',args.weights,'--run-dir',recipient,
                   '--output',output],params,folder/(stage+'.log'),900,receipt)
        prediction=read(receipt)
        require(prediction['delivery_status']=='completed' and prediction['test_labels_read'] is False
                and prediction['prediction_sha256']==digest(output) and prediction['prediction_count']==expected,
                'Prediction stage has no matching complete delivery')
    p=folder/'reload/predictions.csv'
    with p.open(newline='',encoding='utf-8-sig') as stream:
        ids=[r['row_id'] for r in csv.DictReader(stream)]
    require(ids==list(map(str,range(expected))) and digest(p)==digest(folder/'predict/predictions.csv') and
            observed_fits(disabled)==0,'Disagreement or fit during independent deployment')
    mark=dict(source=source_identity(ROOT),case=case,arm=arm,election=digest(base/'cv_election.json'),
         model=actual['model_sha256'],members=actual['ensemble_components'] or [actual['single_candidate']],weights=actual['weights'],
         search_rows=status['training_rows'],final_rows=actual['training_rows'],candidate_fits_including_search_refit=original_fits,
         additional_matched_refit=observed_fits(ledger) if ledger else 0,predictions=digest(p),prediction_rows=expected,
         independent_reload=True,model_api=0,official_test_access=False,completed_at=datetime.now(timezone.utc).isoformat())
    save(folder/'sealed.json',mark)
    print(case,arm,'sealed',mark,flush=True)


def inner_audit(folder,meta):
    from superagent.prediction_evidence import fingerprint
    native=folder/'run/agent'
    history=read(native/'history.json')
    tasks=load_training_task(folder/'training.zip',read_declarations=True)
    y=tasks.y_train
    groups,_=development_groups(tasks)
    allkeys=tuple(read(native/'cv_election.json')['choice']['evidence']['scores'])
    origins=joblib.load(folder/'row_origins.joblib')
    require(digest(folder/'row_origins.joblib')==meta['origins'] and len(origins)==len(y),'Row origin alignment differs')
    seen=np.zeros(len(y),int)
    fold_ids=np.zeros(len(y),int)
    counts=[]
    majority_correct=0
    from superagent.splits import sample_groups
    exact=sample_groups(tasks,'exact_rows')
    for j in range(len(allkeys)):
        file='primary_split.json' if j==0 else 'confirmation_'+str(j)+'_split.json'
        row=read(native/file)
        fit,held=map(np.asarray,(row['fit'],row['held']))
        require(not set(groups[fit])&set(groups[held]) and not set(exact[fit])&set(exact[held]) and
                len(fit)+len(held)==len(y) and fingerprint(held)==row['row_sha256'] and
                fingerprint(y[held])==row['label_sha256'],'A training group or exact row escaped its fold')
        seen[held]+=1
        fold_ids[held]=j
        labels,freq=np.unique(y[fit],return_counts=True)
        majority_correct+=int(np.sum(y[held]==labels[np.argmax(freq)]))
        counts.append(dict(fit=len(fit),held=len(held),added_in_fit=int(origins[fit].sum()),added_in_held=int(origins[held].sum()),
                           overlapping_groups=0,overlapping_exact_rows=0))
    require(np.all(seen==1) and sum(x['added_in_held'] for x in counts)==meta['added'],'Incomplete rotation')
    candidates=[]
    pool={}
    for row in history:
        if row['status']!='completed':
            continue
        artifact=native/row['oof_file']
        require(digest(artifact)==row['oof_sha256'] and row['coverage_min']==row['coverage_max']==1,'OOF record changed')
        with np.load(artifact,allow_pickle=False) as z:
            require(np.array_equal(z['fold_id'],fold_ids) and len(z['predictions'])==len(y) and
                    abs((z['predictions']==y).mean()-row['search_score'])<1.e-12,'OOF score provenance differs')
            pool[row['candidate']]=dict(pred=z['predictions'],proba=z['probabilities'] if 'probabilities' in z else None)
        candidates.append(dict(method=row['candidate'],correct=int(np.sum(pool[row['candidate']]['pred']==y)),
                               fit_accuracy=row['train_score']))
    choice=read(native/'cv_election.json')['choice']
    if len(choice['members'])==1:
        p=pool[choice['members'][0]]['pred']
    else:
        p=np.unique(y)[np.average([pool[n]['proba'] for n in choice['members']],axis=0,weights=choice['weights']).argmax(axis=1)]
    require(abs((p==y).mean()-choice['utility'])<1.e-12,'Frozen election does not reproduce its OOF score')
    return dict(rows=len(y),successful_candidates=len(candidates),failed_candidates=len(history)-len(candidates),
                oof_correct=int((p==y).sum()),oof_accuracy=choice['utility'],lookup_only_correct=majority_correct,
                lookup_only_accuracy=majority_correct/len(y),folds=counts,candidates=candidates,blend_evidence=choice['evidence'])


def grade(out):
    from scripts.study_task1_outer import compare,prediction_csv
    info=read(out/'prepared.json')
    seals={}
    audits={}
    for case in TASKS:
        seals[case]={}
        audits[case]={}
        for arm in ARMS:
            folder=out/case/arm
            sealed=read(folder/'sealed.json')
            require(sealed['predictions']==digest(folder/'reload/predictions.csv') and sealed['independent_reload']
                    and not sealed['official_test_access'] and sealed['model_api']==0,'Missing required sealed run')
            seals[case][arm]=digest(folder/'sealed.json')
            audits[case][arm]=inner_audit(folder,info['cases'][case]['inputs'][arm])
    save(out/'all_runs_locked.json',dict(protocol=digest(PLAN),seals=seals,outer_truth_used_for_model_selection=False))
    results={}
    for case in TASKS:
        rec=info['cases'][case]
        path=out/case/'outer_answers.joblib'
        require(digest(path)==rec['outer_answer_digest'],'Outer answer seal mismatch')
        truth=joblib.load(path)
        y=np.asarray(truth['y']).astype(str)
        g=truth['groups']
        entry={}
        masks={}
        for arm in ARMS:
            item=read(out/case/arm/'sealed.json')
            entry[arm]=dict(run=item,inner=audits[case][arm])
            if arm!='full_pool':
                p=prediction_csv(out/case/arm/'reload/predictions.csv',len(y))
                masks[arm]=p==y
                entry[arm]['outer']=dict(rows=len(y),correct=int(masks[arm].sum()),accuracy=float(masks[arm].mean()))
        results[case]=dict(grouping=rec['grouping'],outer_groups=len(set(g)),total_groups=rec['total_groups'],
            arms=entry,paired=compare(masks['every_round'],masks['end_only'],g),official_test_used=False)
    save(out/'results.json',dict(protocol=digest(PLAN),seal=digest(out/'all_runs_locked.json'),cases=results,model_api=0))
    for k,d in results.items():
        print(k,{a:ar.get('outer',ar['inner']['oof_accuracy']) for a,ar in d['arms'].items()},d['paired'],flush=True)


def memorisation_diagnostic(out):
    """Compare the best exact-row lookup on seen answers with the same rule on unseen rows."""
    from collections import Counter, defaultdict
    results = read(out/'results.json')
    checks = {}
    for case in TASKS:
        folder = out/case/'full_pool'
        task = load_training_task(folder/'training.zip')
        keys = [tuple(map(str, row)) for row in task.X_train]
        answers = defaultdict(Counter)
        for key, label in zip(keys, task.y_train, strict=True):
            answers[key][label] += 1
        seen_correct = sum(max(counts.values()) for counts in answers.values())
        inner = results['cases'][case]['arms']['full_pool']['inner']
        matched = correct = 0
        for i in range(len(inner['folds'])):
            name = 'primary' if i == 0 else f'confirmation_{i}'
            split = read(folder/'run/agent'/(name+'_split.json'))
            fit, held = split['fit'], split['held']
            training_keys = {keys[j] for j in fit}
            matched += sum(keys[j] in training_keys for j in held)
            classes, counts = np.unique(task.y_train[fit], return_counts=True)
            correct += int(np.sum(task.y_train[held] == classes[np.argmax(counts)]))
        require(matched == 0 and correct == inner['lookup_only_correct'], 'Exact lookup control differs from the fold audit')
        checks[case] = dict(rows=len(keys), distinct_literal_feature_rows=len(answers),
                            best_exact_lookup_correct_on_seen=seen_correct, held_rows_found_in_training=matched,
                            held_correct_from_training_majorities=correct, agent_oof_correct=inner['oof_correct'])
    save(out/'memorisation_diagnostic.json', dict(selection_affected=False, cases=checks))


def completion(out):
    """Summarise physical fits, prediction receipts and the final-refit allowance for each decision."""
    results = read(out/'results.json')
    runs = {}
    total = 0
    for case in TASKS:
        runs[case] = {}
        for arm in ARMS:
            folder = out/case/arm
            native = folder/'run/agent'
            receipt = results['cases'][case]['arms'][arm]['run']
            for stage in ('predict', 'reload'):
                prediction = read(folder/stage/'prediction_manifest.json')
                require(prediction['test_labels_read'] is False and prediction['delivery_status']=='completed'
                        and prediction['prediction_sha256']==receipt['predictions']==digest(folder/stage/'predictions.csv')
                        and prediction['prediction_count']==receipt['prediction_rows'], 'Unverified prediction receipt')
            choices = read(native/'decisions.json')
            history = read(native/'history.json')
            require(len(choices)==len(history)+1 and choices[-1]['action']=='stop', 'Decision history incomplete')
            limit = read(folder/'launch.json')['fit_limit']
            bounds, margins = [], []
            for i, (decision, trial) in enumerate(zip(choices[:-1], history, strict=True)):
                require(decision['candidate']==trial['candidate'], 'Feedback order differs')
                if trial['status']=='completed':
                    # Each reservation bounds that candidate's final refit. A vote can include at most three.
                    bounds.append(decision['forecast']['reserved_refits'])
                    worst_vote=sum(sorted(bounds, reverse=True)[:3])
                    margins.append(limit-choices[i+1]['fits_before']-worst_vote)
            fits=observed_fits(folder/'worker_fits.jsonl')+observed_fits(folder/'refit_fits.jsonl')
            require(fits==receipt['candidate_fits_including_search_refit']+receipt['additional_matched_refit'],
                    'Aggregate training count differs')
            total+=fits
            runs[case][arm]=dict(physical_fits=fits, successful_candidates=len(margins),
                                min_fits_left_beyond_any_electable_vote=min(margins), verified_prediction_receipts=2)
    save(out/'completion.json', dict(protocol=results['protocol'], results=digest(out/'results.json'), runs=runs,
         physical_fits=total, model_api_requests=results['model_api'], official_test_access=False,
         memorisation_diagnostic=digest(out/'memorisation_diagnostic.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['pool','prepare','all','arm','refit','grade','complete'])
    for name in ('out','previous','weights','bank','runtime','source','training','destination'):
        parser.add_argument('--'+name,type=lambda v:Path(v).resolve())
    parser.add_argument('--case',choices=TASKS)
    parser.add_argument('--arm',choices=ARMS)
    args=parser.parse_args()
    if args.phase=='pool':
        require(args.source and args.destination, 'pool needs --source and --destination')
        pool_released_archive(args.source, args.destination)
    elif args.phase=='prepare':
        prepare(args.out,args.previous)
    elif args.phase=='refit':
        refit_locked(args.source,args.training,args.destination)
    elif args.phase=='grade':
        grade(args.out)
    elif args.phase=='complete':
        memorisation_diagnostic(args.out)
        completion(args.out)
    elif args.phase=='arm':
        run_arm(args,args.case,args.arm)
    else:
        for case in TASKS:
            for arm in ARMS:
                run_arm(args,case,arm)
        grade(args.out)
