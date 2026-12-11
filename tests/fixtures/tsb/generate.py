#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright 2026 Ulrik Øhrn Erlingsen
"""Create original synthetic TSB keys. No target implementation is used."""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import json
import math
from pathlib import Path
from fractions import Fraction as F
import warnings
import numpy as np
from statsforecast.models import TSB, _demand, _probability, _ses_forecast
from threadpoolctl import threadpool_limits, threadpool_info

def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')

def frac(text):
    # Inputs denote binary64 values; exact arithmetic starts after parsing.
    return F.from_float(float(text))

def field(value):
    if value is None:
        return {'exact': None, 'rounded_f64': None, 'status': 'absent'}
    v = float(value)
    status = 'exact_zero' if value == 0 else 'positive_below_binary64' if v == 0 else 'positive_subnormal' if v < float.fromhex('0x1p-1022') else 'normal'
    return {'exact': f'{value.numerator}/{value.denominator}', 'rounded_f64': v, 'status': status}

def recurrence(case):
    a, b = map(frac, [case['alpha_size'], case['beta_probability']])
    known = case['initialization']['policy'] == 'known_state'
    z = frac(case['initialization']['positive_size']) if known else None
    p = frac(case['initialization']['probability']) if known else None
    rows = []
    for raw in case['demand']:
        y = frac(raw)
        history = 'first_prediction_absent' if p is None else 'known_or_positive_history' if z is not None else 'empirical_no_positive_history'
        before = None if p is None else F(0) if z is None else p*z
        if p is None:
            p = F(y > 0)
            z = y if y > 0 else None
        else:
            p = (1-b)*p + b*int(y > 0)
            if y > 0:
                z = y if z is None else (1-a)*z + a*y
        rate = F(0) if z is None else z*p
        rows.append({'probability_after':field(p), 'positive_size_after':field(z),
                     'rate_after':field(rate), 'one_step_before':field(before), 'one_step_history':history})
    return rows

def cases():
    out=[]
    hand = [
        ['0','0','9','0','0','2','0','17','0','0','0','5'],
        ['4','0','4','0','4','0','4','0'],
        ['0','0','0','0','0','0','0'],
        ['2','3','7','11','19','31','3','1'],
        ['0','8','0','0','0','0','0','0','0','0','0','0','6']]
    def add(name,y,a,b,z=None,p=None):
        out.append({'id':name,'demand':list(map(str,y)),'alpha_size':str(a),'beta_probability':str(b),
                    'initialization':{'policy':'data_start'} if z is None else {'policy':'known_state','positive_size':str(z),'probability':str(p)},
                    'horizons':[0,1,2,7,52,365]})
    for i,a in enumerate(['0','.125','.3','.75','1']):
        for j,b in enumerate(['0','.0625','.2','.5','1']):
            add(f'grid_{i}_{j}',hand[(i+j)%len(hand)],a,b)
    for i,(a,b,p) in enumerate([
        ('0','0','0'),('0','1','1'),('1','0','.375'),('1','1','.375'),
        ('.25','.125','0'),('.25','.125','1'),('.3','.2','.375'),('.75','.5','.125'),
        ('.125','1','0'),('1','.0625','1')]):
        add(f'known_{i}', ['0','0','13','0','1','0','0','5'],a,b,'7',p)
    add('zero_single',['0'],'.3','.2')
    add('zero_24',['0']*24,'1','1')
    add('positive_single',['13'],'.3','.2')
    add('positive_at_end',['0']*17+['6'],'.75','.2')
    add('positive_then_zeros',['13']+['0']*25,'.3','.125')
    add('alternating',['3','0','9','0']*9,'.125','.0625')
    add('size_changes',['1','2','4','8','16','32','16','8','4','2','1'],'.75','.2')
    add('lumpy',['0','0','1','0','100','0','0','3','0','0','0','0','67'],'.3','.2')
    add('zero_run_binary64',['8']+['0']*1100,'.125','.5')
    add('tiny_product',['0','0','1e-300','0'],'.5','.5','1e-300','1e-300')
    add('subnormal_size',['1e-320','0','5e-321','0'],'.5','.5')
    add('large_size',['1e308','0','1.5e308','0','8e307'],'.5','.5')
    add('tiny_probability_step',['1','0','0','2'],'1','5e-324','7','0')
    add('near_one_probability',['0','3','0','0','0','9','0'],'.3','.9999999999999999')
    add('scale_base',['0','0','3','0','11','0','7','0'],'.3','.2')
    add('scale_times_1024',['0','0','3072','0','11264','0','7168','0'],'.3','.2')
    add('known_zero_run',['0']*30,'.75','.125','19','.375')
    assert len(out)==52
    return out

def pack(value):
    if isinstance(value, np.ndarray):
        return {'dtype':str(value.dtype),'shape':list(value.shape),'values':pack(value.tolist())}
    if isinstance(value, dict): return {k:pack(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [pack(v) for v in value]
    if isinstance(value,(float,np.floating)):
        value=float(value)
        return {'nonfinite':'nan' if math.isnan(value) else 'positive_infinity' if value>0 else 'negative_infinity'} if not math.isfinite(value) else value
    if isinstance(value,np.generic):return value.item()
    return value

def captured(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result={'status':'returned','raw':pack(call())}
        except Exception as err:
            result={'status':'exception','type':type(err).__name__,'message':str(err)}
        result['warnings']=[{'category':w.category.__name__,'message':str(w.message)} for w in caught]
    return result

def numeric(raw):
    return None if isinstance(raw,dict) else raw

def comparison(actual, truth, tolerance):
    if isinstance(actual,dict): return 'package_nan_for_absent_prediction' if actual['nonfinite']=='nan' and truth['status']=='absent' else 'package_'+actual['nonfinite']
    if truth['status']=='absent':return 'causal_undefined'
    if truth['status'] in ['positive_below_binary64','positive_subnormal']:
        return 'extreme_arithmetic_requires_qualification'
    expected=truth['rounded_f64']
    return 'within_frozen_bound' if abs(actual-expected)<=tolerance*abs(expected) else 'outside_frozen_bound'

def package_case(case, trace):
    y=np.array(list(map(float,case['demand'])),dtype=np.float64)
    a,b=map(float,[case['alpha_size'],case['beta_probability']])
    result={'id':case['id'],'state_exposure':'Package TSB APIs expose no probability or positive-size state.',
            'known_state_comparison':'not_supported_by_package' if case['initialization']['policy']=='known_state' else 'not_applicable'}
    model=TSB(a,b)
    result['forecast']=captured(lambda:model.forecast(y,h=7,fitted=True))
    fitted=TSB(a,b)
    result['fit_model']=captured(lambda:fitted.fit(y).model_)
    result['predict']=captured(lambda:fitted.predict(h=52))
    result['predict_in_sample']=captured(lambda:fitted.predict_in_sample())
    if case['initialization']['policy']=='known_state':
        result['per_output_comparisons']={'all':'different_initialization_no_parity_claim'}
        return result
    raw=result['forecast'].get('raw',{})
    result['per_output_comparisons']={
        'forecast.mean':[comparison(x,trace[-1]['rate_after'],2e-12) for x in raw.get('mean',{}).get('values',[])],
        'forecast.fitted':[comparison(x,t['one_step_before'],2e-12) for x,t in zip(raw.get('fitted',{}).get('values',[]),trace)]}
    # Every public call is preserved. Prefix calls test that future observations did not initialize earlier forecasts.
    positive=next((i+1 for i,x in enumerate(y) if x>0),len(y))
    points=sorted(set(k for k in [1,2,3,positive-1,positive,positive+1,len(y)//2,len(y)-1,len(y)] if 0<k<=len(y)))
    for name in ['fit_model','predict','predict_in_sample']:
        call=result[name]
        if call['status']!='returned':
            result['per_output_comparisons'][name]={'status':'package_exception'}
            continue
        for key,value in call['raw'].items():
            label=name+'.'+key
            if key=='mean': result['per_output_comparisons'][label]=[comparison(x,trace[-1]['rate_after'],2e-12) for x in value['values']]
            elif key=='fitted': result['per_output_comparisons'][label]=[comparison(x,t['one_step_before'],2e-12) for x,t in zip(value['values'],trace)]
            else: result['per_output_comparisons'][label]='package_diagnostic_outside_fixed_point_forecast_scope'
    result['prefixes']=[]
    for n in points:
        record={'length':n,'forecast':captured(lambda:model.forecast(y[:n],h=2,fitted=True))}
        raw_prefix=record['forecast'].get('raw',{})
        record['mean_comparison']=[comparison(x,trace[n-1]['rate_after'],2e-12) for x in raw_prefix.get('mean',{}).get('values',[])]
        record['fitted_comparison']=[comparison(x,t['one_step_before'],2e-12) for x,t in zip(raw_prefix.get('fitted',{}).get('values',[]),trace[:n])]
        result['prefixes'].append(record)
    result['horizons']=[]
    for h in case['horizons']:
        call=captured(lambda:model.forecast(y,h=h,fitted=False))
        result['horizons'].append({'horizon':h,'result':call,'mean_comparison':[comparison(x,trace[-1]['rate_after'],2e-12) for x in call.get('raw',{}).get('mean',{}).get('values',[])]})
    result['float32_input_diagnostic']=captured(lambda:model.forecast(y.astype(np.float32),h=2,fitted=True))
    diag=result['float32_input_diagnostic']
    result['float32_policy']='Diagnostic for float32 input quantization. Public numeric keys use binary64 inputs. Overflow on cast and all undefined raw fields are retained.'
    if diag['status']=='returned':
        result['per_output_comparisons']['float32_input.mean']=[comparison(x,trace[-1]['rate_after'],2e-5) for x in diag['raw']['mean']['values']]
        result['per_output_comparisons']['float32_input.fitted']=[comparison(x,t['one_step_before'],2e-5) for x,t in zip(diag['raw']['fitted']['values'],trace)]
    return result

def invalids():
    # JSON keeps nonfinite inputs as tokens, never invalid JSON numeric literals.
    base={'alpha_size':'.25','beta_probability':'.5','demand':['3','0','7'],'horizon':3,'policy':'data_start'}
    items=[('empty',{'demand':[]},'empty_batch'),('negative',{'demand':['3','-1']},'invalid_demand'),
           ('nan',{'demand':['NaN']},'invalid_demand'),('infinity',{'demand':['Infinity']},'invalid_demand'),
           ('negative_infinity',{'demand':['-Infinity']},'invalid_demand'),
           ('alpha_negative',{'alpha_size':'-.01'},'invalid_coefficient'),('alpha_above_one',{'alpha_size':'1.01'},'invalid_coefficient'),
           ('beta_negative',{'beta_probability':'-.01'},'invalid_coefficient'),('beta_above_one',{'beta_probability':'1.01'},'invalid_coefficient'),
           ('alpha_nan',{'alpha_size':'NaN'},'invalid_coefficient'),('beta_infinite',{'beta_probability':'Infinity'},'invalid_coefficient'),
           ('horizon_negative',{'horizon':-1},'invalid_horizon'),('matrix',{'demand':[['1','0'],['0','1']]},'invalid_dimensions'),
           ('known_size_zero',{'policy':'known_state','positive_size':'0','probability':'.5'},'invalid_state'),
           ('known_size_negative',{'policy':'known_state','positive_size':'-1','probability':'.5'},'invalid_state'),
           ('known_size_infinite',{'policy':'known_state','positive_size':'Infinity','probability':'.5'},'invalid_state'),
           ('known_probability_negative',{'policy':'known_state','positive_size':'1','probability':'-.01'},'invalid_state'),
           ('known_probability_above_one',{'policy':'known_state','positive_size':'1','probability':'1.01'},'invalid_state'),
           ('known_probability_nan',{'policy':'known_state','positive_size':'1','probability':'NaN'},'invalid_state'),
           ('intervals',{'interval_levels':[95]},'unsupported_intervals'),
           ('automatic_parameters',{'automatic_parameters':True},'unsupported_parameter_search')]
    out=[]
    for name,change,status in items:
        item=dict(base,**change)
        row={'id':name,'input':item,'required_native_status':status,'atomic_update':'If an existing state is supplied, refusal leaves that state unchanged.'}
        if item['policy']=='known_state' or 'automatic_parameters' in item:
            row['package']={'status':'not_called','reason':'No corresponding supplied-state or parameter-search argument.'}
        else:
            row['package']=captured(lambda:TSB(float(item['alpha_size']),float(item['beta_probability'])).forecast(np.array(item['demand'],dtype=np.float64),h=item['horizon'],fitted=True,level=item.get('interval_levels')))
        out.append(row)
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        inputs=cases();exact=[];package=[]
        for case in inputs:
            trace=recurrence(case)
            exact.append({'id':case['id'],'trace':trace,'future':[{'horizon':h,'mean':[trace[-1]['rate_after']['rounded_f64']]*h,'truth':trace[-1]['rate_after']} for h in case['horizons']],
                          'arithmetic_policy':'explicit_refusal_allowed_for_flagged_extremes' if any(v['status'].startswith('positive_') for row in trace for v in row.values() if isinstance(v,dict)) else 'supported_binary64_with_frozen_bounds'})
            package.append(package_case(case,trace))
        write(args.out/'inputs.json',inputs);write(args.out/'exact-expected.json',exact);write(args.out/'package-outputs.json',package);write(args.out/'invalid-records.json',invalids())
        probes=[]
        for raw in [['0'],['0','0','0'],['7'],['0','0','7'],['0','0','7','0','11'],['7','0','11']]:
            y=np.array(list(map(float,raw)),dtype=np.float64)
            probes.append({'input':raw,'demand_helper':captured(lambda:_demand(y)),'probability_helper':captured(lambda:_probability(y)),
                           'size_ses':captured(lambda:_ses_forecast(_demand(y),.25)) if (y>0).any() else {'status':'not_called','reason':'TSB all-zero branch bypasses SES.'},
                           'probability_ses':captured(lambda:_ses_forecast(_probability(y),.5)),
                           'forecast':captured(lambda:TSB(.25,.5).forecast(y,h=4,fitted=True))})
        write(args.out/'package-audit.json',{'probes':probes,'threadpools':threadpool_info(),
              'audit':'Helpers retain positive sizes and form nonzero indicators. SES initializes at its first element, reports a first NaN fitted value, then predicts before each next observation. TSB combines compressed size SES with full occurrence SES. All-zero TSB bypasses SES. No internal TSB state access is claimed.'})
        write(args.out/'properties.json',{'randomness':'None. Ordered hand-authored inputs and coefficient grid.','series_count':len(inputs),
              'stream_splits':'For every series, validate all before/after states; validate chunk boundaries at 0, 1, n//2, n and empty chunks as no-ops.',
              'prefixes':'All exact states are causal. Selected prefixes have independent package calls and full raw fields.',
              'scale_pair':{'base':'scale_base','scaled':'scale_times_1024','factor':'1024','probability':'identical','size_rate_one_step':'multiplied by factor, with absent fields preserved'},
              'future':'All horizons repeat the final rate without state updates; horizon zero returns an empty array.',
              'scoring':'No tuning or accuracy guarantee. One-step values are the state before an observation.'})
if __name__=='__main__':main()
