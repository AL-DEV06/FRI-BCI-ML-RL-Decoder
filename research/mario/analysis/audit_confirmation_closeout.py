"""Independent confirmation audit from saved trial probabilities, without refitting."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results/phase2_008_reserved_confirmation'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    manifest=json.loads((RESULT/'SHA256SUMS.json').read_text())
    for name,sha in manifest['files'].items():
        assert digest(RESULT/name)==sha, name
    local=RESULT/'trial_records.jsonl.gz'
    trials=local if local.exists() else Path(manifest['nvme_trial_records_gz_path'])
    assert digest(trials)==manifest['nvme_trial_records_gz_sha256']
    groups=defaultdict(list); identities=set(); row_count=0
    with gzip.open(trials,'rt',encoding='utf-8') as f:
        for line in f:
            row_count+=1; r=json.loads(line)
            if r['role']!='eval' or r['probability'] is None:
                continue
            assert r['eligible'] and r['calibration_session']!=r['eval_session']
            assert np.isfinite(r['probability']) and 0<=r['probability']<=1
            key=(r['subject_id'],r['eval_session'],r['method'],r['seed'],r['endpoint'],r['diagnostic_regime'])
            ident=(*key,r['trial_id'])
            assert ident not in identities, ident
            identities.add(ident);groups[key].append((r['label'],r['probability']))
    sessions=json.loads((RESULT/'session_seed_metrics.json').read_text())['session_rows']
    primary=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    checked=0; scorable=set()
    for r in sessions:
        key=(r['subject_id'],r['eval_session'],r['method'],r['seed'],r['endpoint'],r['diagnostic_regime'])
        a=r['auc_full_precision']
        if a is None:
            assert r['unscorable_reason']
            continue
        rows=np.asarray(groups[key]); auc=float(roc_auc_score(rows[:,0],rows[:,1]))
        assert abs(auc-a)<1e-12,(key,auc,a)
        assert len(rows)==r['n_eligible_imagery']+r['n_eligible_relaxation']
        scorable.add(key);checked+=1
        if r['endpoint']=='primary_3999ms_2s' and r['diagnostic_regime']=='primary_cued':
            primary[r['method']][r['subject_id']][r['seed']].append(auc)
    assert set(groups)==scorable, 'Unexpected scored trial groups'
    means={m:{sid:float(np.mean([np.mean(v) for v in seeds.values()])) for sid,seeds in people.items()} for m,people in primary.items()}
    expected={5,6,15,18,20,27,28,34,50,54}
    inf=json.loads((RESULT/'confirmation_inference.json').read_text())
    for method,people in means.items():
        assert set(people)==expected
        assert abs(np.mean(list(people.values()))-inf['method_cohort_means_full_precision'][method])<1e-12
    contrasts=[inf['primary_contrast'],*inf['secondary_descriptive_contrasts']]
    audited=[]
    for c in contrasts:
        paired=c['per_participant_paired_differences']; stats=c['full_cohort_inference']
        assert len(paired)==10 and stats is not None
        diffs=np.array([means[c['candidate_method']][p['subject_id']]-means[c['comparator_method']][p['subject_id']] for p in paired])
        np.testing.assert_allclose(diffs,[p['paired_diff'] for p in paired],atol=1e-12,rtol=0)
        rng=np.random.default_rng(20261130)
        ci=np.percentile(diffs[rng.integers(0,10,size=(20000,10))].mean(axis=1),[2.5,97.5])
        np.testing.assert_allclose(ci,[stats['ci_95_low'],stats['ci_95_high']],atol=1e-12,rtol=0)
        assert abs(diffs.mean()-stats['mean_paired_diff'])<1e-12
        audited.append({'contrast':c['contrast_name'],'mean_difference':float(diffs.mean()),'ci95':ci.tolist(),'positive':int((diffs>0).sum())})
    report={'status':'PASS','trial_rows':row_count,'unique_scored_predictions':len(identities),'session_aucs_recomputed':checked,
            'participants':sorted(expected),'method_means':{k:float(np.mean(list(v.values()))) for k,v in means.items()},
            'contrasts':audited,'trial_records_sha256':digest(trials),'compact_hashes_verified':len(manifest['files']),
            'scope':'Independent probability-to-AUC, session/seed/person aggregation and paired bootstrap check. No refitting or outcome-dependent selection.'}
    (RESULT/'independent_closeout_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
