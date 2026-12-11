#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright 2026 Ulrik Øhrn Erlingsen
"""Independent closed-form Decimal and exact identity checks; standard library only."""
import argparse
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError('validation requires assertions enabled; optimized Python is not supported')

def unique(pairs):
    out={}
    for key,val in pairs:
        assert key not in out, f'Duplicate key {key}'
        out[key]=val
    return out

def read(path):
    def bad(value):raise ValueError(f'Nonfinite JSON literal {value}')
    return json.loads(path.read_text(),object_pairs_hook=unique,parse_constant=bad)

def f(raw):return Fraction.from_float(float(raw))
def d(value):return D(value.numerator)/D(value.denominator)
def truth(field):return None if field['exact'] is None else Fraction(field['exact'])

def verify_field(item, exact, approx):
    assert truth(item)==exact
    if exact is None:
        assert item=={'exact':None,'rounded_f64':None,'status':'absent'}
        return
    rounded=float(exact)
    assert item['rounded_f64']==rounded and math.isfinite(rounded)
    status='exact_zero' if exact==0 else 'positive_below_binary64' if rounded==0 else 'positive_subnormal' if rounded<sys.float_info.min else 'normal'
    assert item['status']==status
    if exact==0:assert approx==0
    else:assert abs(d(exact)-approx)<=abs(d(exact))*D('1e-140')

def power(base, exponent):
    return D(1) if exponent==0 else base**exponent

def direct(case, end):
    # Closed-form finite geometric weights, independent of the generator loop.
    a,b=map(lambda x:d(f(x)),[case['alpha_size'],case['beta_probability']])
    obs=[d(f(x)) for x in case['demand'][:end]]
    known=case['initialization']['policy']=='known_state'
    if not known and not obs:return None,None
    if known:
        p0=d(f(case['initialization']['probability']));start=0
    else:p0=D(obs[0]>0);start=1
    q=power(1-b,end-start)*p0
    q+=sum((b*power(1-b,end-i-1) for i in range(start,end) if obs[i]>0),D(0))
    values=[obs[i] for i in range(start,end) if obs[i]>0]
    if known:z0=d(f(case['initialization']['positive_size']))
    else:
        positives=[x for x in obs if x>0]
        if not positives:return q,None
        z0=positives[0];values=positives[1:]
    size=power(1-a,len(values))*z0
    size+=sum((a*power(1-a,len(values)-i-1)*v for i,v in enumerate(values)),D(0))
    return q,size

def classify(actual, item, rel):
    if isinstance(actual,dict):return 'package_nan_for_absent_prediction' if actual['nonfinite']=='nan' and item['status']=='absent' else 'package_'+actual['nonfinite']
    if item['status']=='absent':return 'causal_undefined'
    if item['status'] in ['positive_below_binary64','positive_subnormal']:return 'extreme_arithmetic_requires_qualification'
    expected=item['rounded_f64']
    return 'within_frozen_bound' if abs(actual-expected)<=rel*abs(expected) else 'outside_frozen_bound'

def check_call(call, trace, comparisons=None, rel=2e-12):
    if call['status']!='returned':return
    for name,raw in call['raw'].items():
        if name not in ['mean','fitted']:continue
        assert raw['shape']==[len(raw['values'])]
        if name=='mean':expected=[trace[-1]['rate_after']]*len(raw['values'])
        else:
            expected=[x['one_step_before'] for x in trace]
            assert len(expected)==len(raw['values'])
        calculated=[classify(x,t,rel) for x,t in zip(raw['values'],expected)]
        if comparisons is not None:assert calculated==comparisons[name]

def hashes(root,seal):
    manifest=read(root/'manifest.json'); listed=manifest['files']
    actual={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and p.name!='manifest.json'}
    if actual!=listed:raise ValueError('Manifest mismatch')
    if seal:
        external=read(seal)
        if hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()!=external['manifest_sha256']:
            raise ValueError('Manifest seal mismatch')
        if len(actual)+1!=external['public_file_count']:
            raise ValueError('File count mismatch')
        items=dict(actual);items['manifest.json']=external['manifest_sha256']
        serial=''.join(f'{v}  {k}\n' for k,v in sorted(items.items())).encode()
        if hashlib.sha256(serial).hexdigest()!=external['tree_sha256']:
            raise ValueError('Fixture tree seal mismatch')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--seal',type=Path);p.add_argument('--without-manifest',action='store_true');args=p.parse_args()
    root=args.root
    for path in root.rglob('*.json'):read(path)
    if not args.without_manifest:hashes(root,args.seal)
    cases=read(root/'inputs.json');expected=read(root/'exact-expected.json');outputs=read(root/'package-outputs.json')
    assert len(cases)==len(expected)==len(outputs)==52
    assert len({c['id'] for c in cases})==52
    count=0; flags=Counter(); statuses=Counter()
    with localcontext() as ctx:
        ctx.prec=160
        for case,answer,package in zip(cases,expected,outputs):
            assert case['id']==answer['id']==package['id']
            a,b=map(f,[case['alpha_size'],case['beta_probability']]);known=case['initialization']['policy']=='known_state'
            prevp=f(case['initialization']['probability']) if known else None
            prevz=f(case['initialization']['positive_size']) if known else None
            for i,row in enumerate(answer['trace']):
                y=f(case['demand'][i]);before=None if prevp is None else Fraction(0) if prevz is None else prevp*prevz
                if i==0 and not known:
                    prob=Fraction(y>0);size=y if y>0 else None
                else:
                    prob=prevp+b*(int(y>0)-prevp)
                    size=prevz if y==0 else y if prevz is None else prevz+a*(y-prevz)
                rate=Fraction(0) if size is None else prob*size
                q,z=direct(case,i+1);dq,dz=direct(case,i)
                before_dec=None if dq is None else D(0) if dz is None else dq*dz
                verify_field(row['probability_after'],prob,q)
                verify_field(row['positive_size_after'],size,z)
                verify_field(row['rate_after'],rate,D(0) if z is None else q*z)
                verify_field(row['one_step_before'],before,before_dec)
                assert row['one_step_history']==('first_prediction_absent' if prevp is None else 'known_or_positive_history' if prevz is not None else 'empirical_no_positive_history')
                assert 0<=prob<=1 and (size is None or size>0)
                for field in row.values():
                    if isinstance(field,dict):flags[field['status']]+=1
                prevp,prevz=prob,size;count+=1
            # Separate streaming pass in chunks, including empty chunks.
            sp= d(f(case['initialization']['probability'])) if known else None
            sz= d(f(case['initialization']['positive_size'])) if known else None
            cuts=sorted([0,0,1,len(case['demand'])//2,len(case['demand']),len(case['demand'])])
            da,db=d(a),d(b)
            for left,right in zip(cuts,cuts[1:]):
                for raw in case['demand'][left:right]:
                    obs=d(f(raw))
                    if sp is None:sp=D(obs>0);sz=obs if obs>0 else None
                    else:
                        sp=sp+db*(D(obs>0)-sp)
                        if obs>0:sz=obs if sz is None else sz+da*(obs-sz)
                q,z=direct(case,right)
                if q is None:
                    assert sp is None and sz is None
                    continue
                assert abs(sp-q)<=D('1e-140')*max(abs(q),D('1e-1000'))
                assert (sz is None)==(z is None)
                if z is not None:assert abs(sz-z)<=abs(z)*D('1e-140')
            for future,h in zip(answer['future'],case['horizons']):
                assert future['horizon']==h and future['truth']==answer['trace'][-1]['rate_after']
                assert future['mean']==[future['truth']['rounded_f64']]*h
            if known:
                assert package['known_state_comparison']=='not_supported_by_package'
            else:
                comp=package['per_output_comparisons']
                for name in ['forecast','fit_model','predict','predict_in_sample']:
                    call=package[name]
                    mapped={k:comp[name+'.'+k] for k in ['mean','fitted'] if name+'.'+k in comp}
                    check_call(call,answer['trace'],mapped)
                if 'float32_input_diagnostic' in package:
                    mapped={k:comp['float32_input.'+k] for k in ['mean','fitted']}
                    check_call(package['float32_input_diagnostic'],answer['trace'],mapped,rel=2e-5)
                for prefix in package['prefixes']:
                    n=prefix['length'];check_call(prefix['forecast'],answer['trace'][:n],{'mean':prefix['mean_comparison'],'fitted':prefix['fitted_comparison']})
                for horizon in package['horizons']:
                    check_call(horizon['result'],answer['trace'],{'mean':horizon['mean_comparison']})
                for values in comp.values():
                    if isinstance(values,list):statuses.update(values)
        byid={x['id']:x for x in expected};base=byid['scale_base'];scaled=byid['scale_times_1024']
        for row,other in zip(base['trace'],scaled['trace']):
            for name in ['probability_after','positive_size_after','rate_after','one_step_before']:
                x,y=truth(row[name]),truth(other[name])
                assert (x is None and y is None) or (x is not None and y==x*(1 if name=='probability_after' else 1024))
    # Frozen ordinary f64 package checks must pass, including every selected prefix and horizon.
    for case,out in zip(cases,outputs):
        if case['initialization']['policy']=='known_state':continue
        for key,values in out['per_output_comparisons'].items():
            if isinstance(values,list) and not key.startswith('float32_input'):
                assert 'outside_frozen_bound' not in values,(out['id'],key)
        for pre in out['prefixes']:
            assert 'outside_frozen_bound' not in pre['mean_comparison']+pre['fitted_comparison']
        for h in out['horizons']:assert 'outside_frozen_bound' not in h['mean_comparison']
    invalid=read(root/'invalid-records.json')
    if len(invalid)!=21:raise ValueError('Invalid-record count mismatch')
    print(json.dumps({'status':'passed','series':len(cases),'states':count,'invalid_or_unsupported_records':len(invalid),'field_status_counts':dict(flags),'package_top_level_comparison_counts':dict(statuses)},sort_keys=True))
if __name__=='__main__':main()
