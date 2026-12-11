# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright 2026 Ulrik Øhrn Erlingsen
"""Check the sealed synthetic Pareto/NBD bundle and optional replay."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import decimal
D=decimal.Decimal
decimal.getcontext().prec=100

def require(ok,msg=''):
    if not ok:raise AssertionError(msg)

def load(path):
    def reject(value):raise ValueError('nonfinite JSON token '+value)
    return json.loads(path.read_text(),parse_constant=reject)

def near(a,b,t):
    return abs(float(a)-float(b))<=t['absolute']+t['relative']*abs(float(b))

def valid(row):
    p=row['parameters']
    if not all(isinstance(v,(float,int)) and math.isfinite(v) and v>0 for v in p):return False
    x,tx,T,h=(row[k] for k in ('x','tx','T','h'))
    if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in (x,tx,T,h)):return False
    return x>=0 and x==math.floor(x) and T>0 and 0<=tx<=T and (x!=0 or tx==0) and h>=0

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--regenerated',type=Path);args=parser.parse_args()
    root=args.bundle;tol=load(root/'tolerances.json')
    manifest=load(root/'manifest.json')
    paths=sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='manifest.json')
    require(paths==sorted(manifest['files']), 'unexpected or missing bundle file')
    for name,expected in manifest['files'].items():
        path=root/name;require(hashlib.sha256(path.read_bytes()).hexdigest()==expected['sha256'],name)
        require(path.stat().st_size==expected['bytes'],name)
        if path.suffix=='.json':load(path)
    inputs=load(root/'fixed-input.json');expected=load(root/'fixed-expected.json')
    require(len(inputs)==len(expected)==52)
    raw_unqualified={key:0 for key in ('log_likelihood','probability_active','expected_purchases')}
    maximum={key:D(0) for key in raw_unqualified}
    byid={v['id']:v for v in expected}
    for row,e in zip(inputs,expected):
        require(valid(row) and row['id']==e['id'])
        hp=e['independent']
        require(D(0)<=D(hp['probability_active'])<=D(1))
        require(D(hp['expected_purchases'])>=0)
        if row['tx']==row['T']:require(D(hp['probability_active'])==1)
        if row['h']==0:require(D(hp['expected_purchases'])==0)
        if row['x']==0:require(D(hp['probability_active'])<1)
        if 'equal_rate_relative_integral_error' in hp:require(D(hp['equal_rate_relative_integral_error'])<D('1e-50'))
        require(D(e['independent_crosscheck']['exposure_relative_error'])<D('1e-60'))
        for key in raw_unqualified:
            error=abs(D(hp[key])-D(e['independent_crosscheck'][key]));maximum[key]=max(maximum[key],error)
            require(error<=D(str(tol['precision_checks']['fixed_absolute_difference_maximum'])))
            raw=e['raw_package'][key]
            if raw['value'] is None:require(raw['status']!='finite' and not raw['qualified'])
            else:
                require(math.isfinite(raw['value']) and raw['status']=='finite')
                require(raw['qualified']==near(raw['value'],hp[key],tol['fixed'][key]))
            raw_unqualified[key]+=not raw['qualified']
        if 'scale_of' in row:
            base=byid[row['scale_of']]['independent'];k=D(str(row['scale_factor']))
            require(near(hp['log_likelihood'],D(base['log_likelihood'])-D(row['x'])*k.ln(),tol['fixed']['log_likelihood']))
            for key in ('probability_active','expected_purchases'):require(near(hp[key],base[key],tol['fixed'][key]))
    refusals=load(root/'refusals.json')
    for case in refusals['domain_cases']:require(not valid(case['input']))
    for case in refusals['weight_refusals']:
        weights=case['weights']
        require(not (all(isinstance(w,(float,int)) and math.isfinite(w) and w>=0 for w in weights) and sum(weights)>0))
    fit=load(root/'fit.json');require(fit['status']=='qualified_local_stationary_optimum')
    a=next(v for v in fit['attempts'] if v['id']==fit['selected_attempt'])
    require(a['success'] and a['log_score_infinity_norm']<tol['fit']['log_score_infinity_norm_maximum'])
    require(not fit['deliberately_exhausted_attempt']['success'] and not fit['deliberately_exhausted_attempt']['selected'])
    ref=fit['independent_selected'];require(ref['success'] and ref['log_score_infinity_norm']<tol['fit']['log_score_infinity_norm_maximum'])
    for p,q in zip(fit['parameters'],ref['parameters']):require(near(p,q,tol['fit']['parameters']))
    for attempt in fit['attempts']:
        if attempt['success']:
            for p,q in zip(attempt['parameters'],fit['parameters']):require(near(p,q,tol['fit']['parameters']))
    nll=fit['independent_full_high_precision_negative_log_likelihood']
    require(near(a['unscaled_total_negative_log_likelihood'],nll,tol['fit']['total_negative_log_likelihood']))
    require(near(a['package_scaled_objective']-fit['scaled_objective_correction'],nll,tol['fit']['total_negative_log_likelihood']))
    require(near(ref['objective'],nll,tol['fit']['total_negative_log_likelihood']))
    require(min(fit['independent_hessian_eigenvalues'])>tol['precision_checks']['fit_hessian_minimum_eigenvalue'])
    require(fit['independent_hessian_condition']<tol['precision_checks']['fit_hessian_maximum_condition'])
    require(fit['quadrature_order_objective_difference']<tol['precision_checks']['fit_quadrature_objective_difference_maximum'])
    for check in fit['independent_score_finite_differences']:require(check['max_absolute_difference']<tol['fit']['log_score_infinity_norm_maximum'])
    for case in fit['fitted_predictions']:
        for key,raw in case['raw_package'].items():require(raw['qualified'] and near(raw['value'],case['independent'][key],tol['fit']['predictions']))
    t=fit['transformations']
    require(near(t['weighted_total_nll'],t['repeated_total_nll'],tol['fit']['total_negative_log_likelihood']))
    require(near(t['weighted_total_nll'],t['independent_high_precision_weighted_nll'],tol['fit']['total_negative_log_likelihood']))
    require(near(t['package_normalized_nll']*t['weights_mean'],t['package_repeated_objective'],tol['fit']['total_negative_log_likelihood']))
    require(t['maximum_log_likelihood_jacobian_error']<tol['fixed']['log_likelihood']['absolute'])
    rows=load(root/'fit-input.json');require(len(rows)==1000)
    require(all(valid({**row,'parameters':[1,1,1,1],'h':0}) for row in rows))
    if args.regenerated:
        for name in manifest['generated_files']:require((root/name).read_bytes()==(args.regenerated/name).read_bytes(),'replay differs: '+name)
    print(json.dumps({'status':'passed','fixed_cases':len(inputs),'fit_customers':len(rows),'domain_refusals':len(refusals['domain_cases']),
        'unqualified_package_outputs':raw_unqualified,'maximum_independent_absolute_difference':{k:str(v) for k,v in maximum.items()},
        'byte_identical_replay_checked':bool(args.regenerated)},sort_keys=True))

if __name__=='__main__':main()
