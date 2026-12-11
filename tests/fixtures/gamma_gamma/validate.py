# SPDX-License-Identifier: MIT OR Apache-2.0
"""Validate the serialized keys independently, without importing the generator."""
import argparse
import hashlib
import json
import math
import warnings
from fractions import Fraction
from pathlib import Path

if not __debug__:
    raise RuntimeError('validation requires assertions enabled; optimized Python is not supported')

import mpmath as mp
import numpy as np
from scipy.stats import betaprime
from lifetimes import GammaGammaFitter
import pandas as pd

mp.mp.dps=90

def number(v):
    return mp.mpf(str(v))

def likelihood(ps,x,m):
    p,q,v=map(number,ps); x=number(x); m=number(m); a=p*x; t=x*m/v
    # Beta-prime density evaluated using the beta function and its scale Jacobian.
    return -mp.log(m)-mp.log(mp.beta(a,q))+a*mp.log(t)-(a+q)*mp.log1p(t)

def check_mean(record,ps,x=None,m=None):
    p,q,v=map(number,ps); shape=q if x is None else p*x+q
    if shape<=1:
        assert record['status']=='unbounded' and record['value'] is None
        assert record['required_api_action']=='refuse_unbounded_mean'
        return
    rate=v if x is None else v+x*number(m)
    # Integrating p/nu against the gamma posterior gives this gamma ratio.
    value=p*rate*mp.gamma(shape-1)/mp.gamma(shape)
    assert record['status']=='finite'
    assert abs(number(record['decimal_60'])-value) < abs(value)*mp.mpf('1e-58')
    rational=Fraction(record['exact_rational'])
    assert abs(mp.mpf(rational.numerator)/rational.denominator-value) < abs(value)*mp.mpf('1e-75')
    assert math.isclose(record['value'],float(value),abs_tol=2e-10,rel_tol=2e-12)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('bundle',type=Path); args=parser.parse_args(); b=args.bundle
    fixed=json.loads((b/'fixed.json').read_text()); fit=json.loads((b/'synthetic_fit.json').read_text())
    trans=json.loads((b/'transformations.json').read_text())
    for row in fixed['fixed_cases']:
        ps=[row['parameters'][k] for k in ['p','q','v']]; x=row['x']; m=row['average_value']
        ll=likelihood(ps,x,m)
        assert abs(number(row['log_likelihood_decimal_60'])-ll)<mp.mpf('1e-55')
        assert math.isclose(row['log_likelihood'],float(ll),abs_tol=2e-10,rel_tol=2e-12)
        assert math.isclose(-row['reference_one_row_nll'],float(ll),abs_tol=2e-10,rel_tol=2e-12)
        check_mean(row['population_mean'],ps); check_mean(row['conditional_mean'],ps,x,m)
        assert abs(float(GammaGammaFitter._negative_log_likelihood(np.log(ps),np.array([x]),np.array([m]),np.array([1.]),0.0))+float(ll))<2e-10
        f=GammaGammaFitter(0.0); f.params_=pd.Series(ps,index=['p','q','v'])
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            raw=float(np.asarray(f.conditional_expected_average_profit(np.array([x]),np.array([m])))[0])
        saved_raw=row['reference_raw_conditional_mean']
        if math.isnan(raw):
            assert saved_raw['status']=='nan' and saved_raw['value'] is None
        elif math.isinf(raw):
            assert saved_raw['status']==('positive_infinity' if raw>0 else 'negative_infinity')
            assert saved_raw['value'] is None
        else:
            assert saved_raw['status']=='finite' and raw==saved_raw['value']
        if ps[1]==1:
            assert row['reference_raw_conditional_mean']['status']=='nan'
            assert row['reference_assessment']=='reference_nan_at_q_one_use_source_equation'
        if row['conditional_mean']['status']=='unbounded':
            assert row['reference_assessment']=='reference_outside_finite_mean_domain_do_not_use_as_oracle'
    for row in fixed['population_only_cases']:
        assert row['x']==0 and 'average_value' not in row and 'log_likelihood' not in row
        check_mean(row['population_mean'],[row['parameters'][k] for k in ['p','q','v']])
    x=np.array([r['x'] for r in fit['histories']],dtype=float)
    m=np.array([r['average_value'] for r in fit['histories']])
    diagnostics=[]
    for key,hp_key,prediction_key in [
        ('reference_parameters','reference_high_precision_diagnostics','reference_conditional_means'),
        ('independent_run','independent_high_precision_diagnostics','independent_conditional_means')]:
        param_dict=fit[key]['parameters'] if key=='independent_run' else fit[key]
        ps=[param_dict[k] for k in ['p','q','v']]; p,q,v=map(number,ps)
        values=[likelihood(ps,int(xx),float(mm)) for xx,mm in zip(x,m)]
        total=mp.fsum(values)
        assert abs(total-number(fit[hp_key]['total_log_likelihood_decimal_60']))<mp.mpf('1e-53')
        independent_double_total=float(np.sum(betaprime.logpdf(m,float(p)*x,float(q),scale=float(v)/x)))
        assert abs(independent_double_total-float(total))<2e-7
        reference_average=float(GammaGammaFitter._negative_log_likelihood(np.log(ps),x,m,np.ones(len(x)),0.0))
        assert abs(reference_average+float(total)/len(x))<2e-10
        # A separate numerical derivative of the 90-digit beta-prime expression.
        logps=[mp.log(t) for t in [p,q,v]]; step=mp.mpf('1e-18'); grad=[]
        for j in range(3):
            plus=logps.copy(); minus=logps.copy(); plus[j]+=step; minus[j]-=step
            pp=list(map(mp.exp,plus)); pm=list(map(mp.exp,minus))
            llp=mp.fsum(likelihood(pp,int(xx),float(mm)) for xx,mm in zip(x,m))
            llm=mp.fsum(likelihood(pm,int(xx),float(mm)) for xx,mm in zip(x,m))
            grad.append(-(llp-llm)/(2*step*len(x)))
        limit=mp.mpf('2e-9') if key=='independent_run' else mp.mpf('1e-7')
        assert max(map(abs,grad))<limit
        for computed,saved in zip(grad,fit[hp_key]['average_nll_log_gradient_decimal_60']):
            assert abs(computed-number(saved))<mp.mpf('1e-32')
        for xx,mm,pred in zip(x,m,fit[prediction_key]):
            rate=v+number(int(xx))*number(float(mm)); shape=p*int(xx)+q
            expected=p*rate*mp.gamma(shape-1)/mp.gamma(shape)
            assert math.isclose(pred,float(expected),abs_tol=2e-10,rel_tol=2e-12)
        diagnostics.append({'kind':key,'total_log_likelihood':float(total),'gradient_infinity_norm':float(max(map(abs,grad)))})
    ps=[trans['parameters'][k] for k in ['p','q','v']]
    for weights,nll_key,ll_key in [(trans['integer_weights'],'reference_average_nll','total_log_likelihood'),
                                   (trans['fractional_weights'],'fractional_reference_average_nll','fractional_total_log_likelihood')]:
        total=mp.fsum(number(w)*likelihood(ps,x,m) for x,m,w in zip(trans['x'],trans['average_values'],weights))
        assert abs(float(total)-trans[ll_key])<2e-10
        assert abs(-float(total)/sum(weights)-trans[nll_key])<2e-10
    assert abs(trans['reference_average_nll']-trans['expanded_reference_average_nll'])<2e-10
    for case in trans['rescaled_cases']:
        c=case['scale']; cps=[case['parameters'][k] for k in ['p','q','v']]
        assert abs(case['reference_average_nll']-trans['reference_average_nll']-math.log(c))<2e-10
        check_mean(case['population_mean'],cps)
        for x,m,pred in zip(trans['x'],case['average_values'],case['reference_conditional_means']):
            p,q,v=map(number,cps); expected=p*(v+x*number(m))*mp.gamma(p*x+q-1)/mp.gamma(p*x+q)
            assert math.isclose(pred,float(expected),abs_tol=2e-10,rel_tol=2e-12)
    if (b/'SHA256SUMS').exists():
        for line in (b/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            if hashlib.sha256((b/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'File digest mismatch: {name}')
    print(json.dumps({'validated':True,'fixed_cases':len(fixed['fixed_cases']),
                      'population_only_cases':len(fixed['population_only_cases']),
                      'histories':len(fit['histories']),'fitted_predictions':2000,'diagnostics':diagnostics},sort_keys=True))

if __name__=='__main__':
    main()
