# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate fresh synthetic gamma-gamma reference keys. No native code is used."""
import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import io
import json
import math
import platform
import sys
import warnings
from fractions import Fraction
from pathlib import Path

if not __debug__:
    raise RuntimeError('Run without optimization so validation assertions remain active.')

import mpmath as mp
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import digamma, polygamma
from scipy.stats import betaprime
from lifetimes import GammaGammaFitter
import lifetimes
import lifetimes.fitters as reference_fitters

mp.mp.dps = 80
SEED = 20261109024
TRUE = [2.4, 4.2, 18.0]
STARTS = [[1., 2., 10.], [3., 4., 20.], [.5, 1.5, 5.], [5., 8., 40.]]
TOLERANCES = {
    'fixed_log_likelihood': {'absolute': 2e-10, 'relative': 2e-12},
    'fixed_mean': {'absolute': 2e-10, 'relative': 2e-12},
    'fit_parameters': {'absolute': 2e-5, 'relative': 2e-5},
    'fit_total_log_likelihood': {'absolute': 2e-7, 'relative': 2e-11},
    'fit_conditional_mean': {'absolute': 2e-5, 'relative': 2e-5},
    'fit_average_nll_log_gradient_infinity_norm': 1e-7,
    'independent_average_nll_log_gradient_infinity_norm': 2e-9,
    'justification': 'Fixed tolerances cover double-precision log-gamma cancellation on this bounded grid. Fit tolerances allow termination-level parameter movement along the p/v tradeoff while requiring an independently stationary optimum and a tightly matched objective. These constants are declared before any fit or implementation comparison.'
}
SETTINGS = {'penalizer_coef': 0.0, 'q_constraint': False,
    'parameter_coordinates': 'log(p), log(q), log(v)',
    'initial_params_semantics': 'Lifetimes initial_params are log parameters, not natural parameters.',
    'reference': {'method_argument': None, 'resolved_method': 'BFGS', 'tol': 1e-8,
                  'options': {'maxiter': 2000, 'gtol': 1e-8, 'disp': False},
                  'bounds': None, 'jac': True,
                  'version_pinned_defaults': {'norm': 'infinity', 'xrtol': 0.0, 'c1': 0.0001, 'c2': 0.9},
                  'starts_natural': STARTS,
                  'selection': 'Smallest average unpenalized NLL among successful runs; first run breaks ties.'},
    'independent': {'method': 'trust-exact', 'tol': 1e-10,
                    'options': {'maxiter': 2000, 'gtol': 1e-10},
                    'start_natural': [2., 3., 12.],
                    'version_pinned_defaults': {'initial_trust_radius': 1.0, 'max_trust_radius': 1000.0, 'eta': 0.15},
                    'objective': 'SciPy beta-prime logpdf with a=p*x, b=q, scale=v/x; analytic source-equation score and Hessian.'}}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def close(a, b, kind):
    t = TOLERANCES[kind]
    if not math.isclose(float(a), float(b), rel_tol=t['relative'], abs_tol=t['absolute']):
        raise AssertionError((kind, a, b))


def decimal(value):
    return mp.mpf(str(value))


def equation_ll(p, q, v, x, m):
    p,q,v,x,m = map(decimal, [p,q,v,x,m])
    a = p*x
    return (mp.loggamma(a+q)-mp.loggamma(a)-mp.loggamma(q)
            +a*mp.log(x)+(a-1)*mp.log(m)+q*mp.log(v)-(a+q)*mp.log(v+x*m))


def mean_key(p,q,v,x=None,m=None):
    p,q,v = map(lambda z: Fraction(str(z)), [p,q,v])
    shape = q if x is None else p*x+q
    if shape <= 1:
        return {'status': 'unbounded', 'value': None, 'decimal_60': None,
                'exact_rational': None, 'required_api_action': 'refuse_unbounded_mean'}
    val = p*v/(q-1) if x is None else p*(v+x*Fraction(str(m)))/(shape-1)
    return {'status': 'finite', 'value': float(val),
            'decimal_60': mp.nstr(mp.mpf(val.numerator)/val.denominator, 60),
            'exact_rational': str(val), 'required_api_action': 'return_finite_mean'}


def raw_key(value):
    value = float(np.asarray(value).reshape(-1)[0])
    if math.isnan(value):
        return {'status': 'nan', 'value': None, 'symbol': 'NaN'}
    if math.isinf(value):
        return {'status': 'positive_infinity' if value > 0 else 'negative_infinity', 'value': None,
                'symbol': '+Infinity' if value > 0 else '-Infinity'}
    return {'status': 'finite', 'value': value, 'symbol': None}


def reference_mean(p,q,v,x,m):
    f = GammaGammaFitter(penalizer_coef=0.0)
    f.params_ = pd.Series([p,q,v], index=['p','q','v'], dtype=float)
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        return raw_key(f.conditional_expected_average_profit(np.array([x]), np.array([m])))


def reference_nll(params, x, m, weights):
    return float(GammaGammaFitter._negative_log_likelihood(np.log(params), np.asarray(x), np.asarray(m), np.asarray(weights), 0.0))


def fixed_keys():
    params = [[.125,.25,.75], [.25,.5,2.], [.5,1.,3.], [2.,1.,7.5],
              [3.25,1.,.125], [.75,.875,13.], [.25,1.0009765625,.125],
              [1.25,2.,8.], [3.,4.5,20.], [12.,8.,.001],
              [.875,.9990234375,1024.], [30.,20.,1000.]]
    histories = [(1,.03125),(2,.75),(6,7.5),(8,123.25),(25,4096.)]
    rows=[]
    for ps in params:
        p,q,v=ps
        for x,m in histories:
            ll=equation_ll(p,q,v,x,m)
            nll=reference_nll(ps,[x],[m],[1.])
            close(-nll,ll,'fixed_log_likelihood')
            close(betaprime.logpdf(m,p*x,q,scale=v/x),ll,'fixed_log_likelihood')
            cm=mean_key(p,q,v,x,m)
            rm=reference_mean(p,q,v,x,m)
            if q==1:
                if rm['status']!='nan': raise AssertionError(('expected nan status', rm))
                close(cm['value'], m+v/x, 'fixed_mean')
                assessment='reference_nan_at_q_one_use_source_equation'
            elif cm['status']=='unbounded':
                assessment='reference_outside_finite_mean_domain_do_not_use_as_oracle'
            else:
                if rm['status']!='finite': raise AssertionError(('expected finite status', rm))
                close(cm['value'],rm['value'],'fixed_mean')
                assessment='agrees_on_finite_conditional_mean'
            rows.append({'id':f'fixed_{len(rows)+1:03}', 'parameters':dict(zip(['p','q','v'],ps)),
                'x':x,'average_value':m,'posterior_shape':p*x+q,
                'log_likelihood':float(ll),'log_likelihood_decimal_60':mp.nstr(ll,60),
                'reference_one_row_nll':nll,'population_mean':mean_key(p,q,v),
                'conditional_mean':cm,'reference_raw_conditional_mean':rm,
                'reference_assessment':assessment})
    pop=[]
    for i,(p,q,v) in enumerate(params):
        pop.append({'id':f'population_{i+1:02}', 'parameters':dict(zip(['p','q','v'],[p,q,v])),
                    'x':0,'scope':'population_only_no_observed_average_or_likelihood',
                    'population_mean':mean_key(p,q,v)})
    return {'fixed_cases':rows,'population_only_cases':pop}


def independent_fns(x,m):
    n=len(x)
    def objective(z):
        p,q,v=np.exp(z)
        return -float(np.mean(betaprime.logpdf(m,p*x,q,scale=v/x)))
    def derivatives(z):
        p,q,v=np.exp(z); a=p*x; b=a+q; d=v+x*m
        s=np.array([np.sum(x*(digamma(b)-digamma(a)+np.log(x*m)-np.log(d))),
                    np.sum(digamma(b)-digamma(q)+np.log(v)-np.log(d)),
                    np.sum(q/v-b/d)])
        h=np.array([[np.sum(x*x*(polygamma(1,b)-polygamma(1,a))), np.sum(x*polygamma(1,b)), np.sum(-x/d)],
                    [np.sum(x*polygamma(1,b)), np.sum(polygamma(1,b)-polygamma(1,q)), np.sum(1/v-1/d)],
                    [np.sum(-x/d), np.sum(1/v-1/d), np.sum(-q/v**2+b/d**2)]])
        t=np.array([p,q,v])
        return -t*s/n, -(h*t[:,None]*t[None,:]+np.diag(t*s))/n
    return objective, lambda z: derivatives(z)[0], lambda z: derivatives(z)[1]


def result_key(r):
    return {'success':bool(r.success),'status':int(r.status),'message':str(r.message),
            'iterations':int(r.nit),'function_evaluations':int(r.nfev),
            'gradient_evaluations':int(r.njev), 'log_parameters':r.x.tolist(),
            'parameters':dict(zip(['p','q','v'],np.exp(r.x).tolist())),
            'average_negative_log_likelihood':float(r.fun),
            'average_nll_log_gradient':r.jac.tolist(),
            'average_nll_log_gradient_infinity_norm':float(np.max(np.abs(r.jac)))}


def high_precision_diagnostics(ps,x,m):
    p,q,v=map(decimal,ps); n=len(x)
    ll=mp.mpf(0); score=[mp.mpf(0)]*3
    for xx,mm in zip(x,m):
        xx=decimal(int(xx)); mm=decimal(float(mm)); a=p*xx; d=v+xx*mm
        ll+=equation_ll(p,q,v,xx,mm)
        score[0]+=xx*(mp.digamma(a+q)-mp.digamma(a)+mp.log(xx*mm)-mp.log(d))
        score[1]+=mp.digamma(a+q)-mp.digamma(q)+mp.log(v)-mp.log(d)
        score[2]+=q/v-(a+q)/d
    grad=[-t*s/n for t,s in zip([p,q,v],score)]
    return {'total_log_likelihood':float(ll),'total_log_likelihood_decimal_60':mp.nstr(ll,60),
            'average_nll_log_gradient':[float(g) for g in grad],
            'average_nll_log_gradient_decimal_60':[mp.nstr(g,60) for g in grad],
            'average_nll_log_gradient_infinity_norm':float(max(map(abs,grad)))}


def fit_keys():
    # A single PCG64 generator; calls occur in this order, each draws 1000 values.
    rng=np.random.Generator(np.random.PCG64(SEED))
    x=rng.integers(1,16,size=1000,dtype=np.int64)
    nu=rng.gamma(shape=TRUE[1],scale=1/TRUE[2],size=1000)
    m=rng.gamma(shape=TRUE[0]*x,scale=1/(nu*x),size=1000)
    histories=[{'x':int(xx),'average_value':float(mm)} for xx,mm in zip(x,m)]
    objective,gradient,hessian=independent_fns(x,m)
    saved_minimize=reference_fitters.minimize
    calls=[]
    def capture(*args,**kwargs):
        result=saved_minimize(*args,**kwargs)
        calls.append(result)
        return result
    reference_fitters.minimize=capture
    runs=[]; models=[]
    try:
        for start in STARTS:
            f=GammaGammaFitter(penalizer_coef=0.0)
            error=None
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    f.fit(x,m,weights=np.ones(1000),initial_params=np.log(start),tol=1e-8,
                          q_constraint=False,maxiter=2000,gtol=1e-8)
                except Exception as exc:
                    error=type(exc).__name__
            r=calls[-1]
            record=result_key(r); record['start_natural']=start; record['fit_exception_type']=error
            record['independent_average_nll_log_gradient']=gradient(r.x).tolist()
            close(r.fun,objective(r.x),'fixed_log_likelihood')
            runs.append(record); models.append(f if error is None else None)
    finally:
        reference_fitters.minimize=saved_minimize
    eligible=[i for i,r in enumerate(runs) if r['success'] and r['fit_exception_type'] is None]
    if not eligible: raise AssertionError('No converged reference fits')
    best=min(eligible,key=lambda i:runs[i]['average_negative_log_likelihood'])
    f=models[best]; ps=f.params_.values.tolist()
    refhp=high_precision_diagnostics(ps,x,m)
    if refhp['average_nll_log_gradient_infinity_norm']>=TOLERANCES['fit_average_nll_log_gradient_infinity_norm']: raise AssertionError('reference fit gradient norm')
    close(refhp['total_log_likelihood'],-1000*runs[best]['average_negative_log_likelihood'],'fit_total_log_likelihood')
    independent=minimize(objective,np.log([2.,3.,12.]),method='trust-exact',jac=gradient,hess=hessian,
                         tol=1e-10,options={'maxiter':2000,'gtol':1e-10})
    ind=result_key(independent)
    ips=np.exp(independent.x).tolist()
    indhp=high_precision_diagnostics(ips,x,m)
    if indhp['average_nll_log_gradient_infinity_norm']>=TOLERANCES['independent_average_nll_log_gradient_infinity_norm']: raise AssertionError('independent fit gradient norm')
    if not independent.success: raise AssertionError(ind)
    if np.min(np.linalg.eigvalsh(hessian(independent.x)))<=0: raise AssertionError('hessian not positive definite')
    for a,b in zip(ps,ips): close(a,b,'fit_parameters')
    close(refhp['total_log_likelihood'],indhp['total_log_likelihood'],'fit_total_log_likelihood')
    predictions=np.asarray(f.conditional_expected_average_profit(x,m))
    ipred=[]
    for xx,mm,got in zip(x,m,predictions):
        cm=mean_key(*ps,int(xx),float(mm)); im=mean_key(*ips,int(xx),float(mm))
        close(got,cm['value'],'fixed_mean'); close(got,im['value'],'fit_conditional_mean')
        ipred.append(im['value'])
    return {'id':'synthetic_fit_001','histories':histories,
            'generation':{'seed':SEED,'bit_generator':'PCG64','customers':1000,
                'parameters':dict(zip(['p','q','v'],TRUE)),
                'draw_order':['x = rng.integers(1, 16, size=1000, dtype=int64)',
                              'nu = rng.gamma(shape=q, scale=1/v, size=1000)',
                              'm = rng.gamma(shape=p*x, scale=1/(nu*x), size=1000)'],
                'latent_rate_sha256_little_endian_float64':hashlib.sha256(nu.astype('<f8').tobytes()).hexdigest(),
                'parameterization':'nu has Gamma shape q and rate v; m given nu,x has Gamma shape p*x and rate nu*x. x is independent of nu.',
                'data_rescaling':None},
            'reference_runs':runs,'selected_reference_run_index':best,
            'reference_parameters':dict(zip(['p','q','v'],ps)),
            'reference_total_log_likelihood':refhp['total_log_likelihood'],
            'reference_high_precision_diagnostics':refhp,
            'reference_population_mean':mean_key(*ps),
            'reference_conditional_means':predictions.tolist(),
            'independent_run':ind,'independent_high_precision_diagnostics':indhp,
            'independent_log_nll_hessian_eigenvalues':np.linalg.eigvalsh(hessian(independent.x)).tolist(),
            'independent_conditional_means':ipred}


def transformation_keys():
    ps=[1.75,3.25,12.]
    x=np.array([1.,2.,5.,11.]); m=np.array([.25,7.5,19.,256.]); w=np.array([2.,3.,1.,4.])
    base_nll=reference_nll(ps,x,m,w)
    ll=mp.fsum(decimal(ww)*equation_ll(*ps,xx,mm) for xx,mm,ww in zip(x,m,w))
    close(base_nll,-ll/sum(w),'fixed_log_likelihood')
    expanded_nll=reference_nll(ps,np.repeat(x,w.astype(int)),np.repeat(m,w.astype(int)),np.ones(int(sum(w))))
    close(base_nll,expanded_nll,'fixed_log_likelihood')
    fractional=[0.,.5,1.25,3.]
    fnll=reference_nll(ps,x,m,fractional)
    fll=mp.fsum(decimal(ww)*equation_ll(*ps,xx,mm) for xx,mm,ww in zip(x,m,fractional))
    close(fnll,-fll/sum(fractional),'fixed_log_likelihood')
    rescaled=[]
    for c in [.001,1000.]:
        pp=[ps[0],ps[1],ps[2]*c]; mm=m*c
        nll=reference_nll(pp,x,mm,w)
        close(nll,base_nll+math.log(c),'fixed_log_likelihood')
        means=[reference_mean(*pp,int(xx),float(z))['value'] for xx,z in zip(x,mm)]
        base=[mean_key(*ps,int(xx),float(z))['value'] for xx,z in zip(x,m)]
        for a,b in zip(means,base): close(a,c*b,'fixed_mean')
        rescaled.append({'scale':c,'parameters':dict(zip(['p','q','v'],pp)),
                         'average_values':mm.tolist(),'reference_average_nll':nll,
                         'reference_conditional_means':means,
                         'population_mean':mean_key(*pp)})
    return {'parameters':dict(zip(['p','q','v'],ps)), 'x':x.astype(int).tolist(),
            'average_values':m.tolist(),'integer_weights':w.astype(int).tolist(),
            'reference_average_nll':base_nll, 'total_log_likelihood':float(ll),
            'expanded_reference_average_nll':expanded_nll,
            'weight_convention':'NLL is divided by sum(weights); total LL = -NLL * sum(weights). Weights count customers, not transactions.',
            'fractional_weights':fractional,'fractional_reference_average_nll':fnll,
            'fractional_total_log_likelihood':float(fll),'rescaled_cases':rescaled}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    versions={name:metadata.version(name) for name in ['Lifetimes','numpy','scipy','autograd','mpmath','pandas','dill','python-dateutil','pytz','tzdata']}
    if versions['Lifetimes']!='0.11.3': raise AssertionError(('wrong Lifetimes version', versions['Lifetimes']))
    installed_root=Path(lifetimes.__file__).parent
    source_hashes={
        'fitters/gamma_gamma_fitter.py':'47568cfa16a9c9f45b7b09148e58836bb0ddac9c600200410d0f125393ce65d0',
        'fitters/__init__.py':'77a75fc3763c63943884f2d70c4386f28e3e23c80b1d34ec36469607f0816b8c',
        'utils.py':'036f46b5b2aef3ba39868f9ad38b9e7e11dc19d14775def9c47babc2fc02f4c4'}
    for relative,expected_hash in source_hashes.items():
        if hashlib.sha256((installed_root/relative).read_bytes()).hexdigest()!=expected_hash:
            raise AssertionError(('source hash mismatch', relative))
    if not __debug__: raise RuntimeError('Run without optimization so validation assertions remain active.')
    fixed=fixed_keys(); fit=fit_keys(); transformations=transformation_keys()
    write_json(args.output/'fixed.json',fixed)
    write_json(args.output/'synthetic_fit.json',fit)
    write_json(args.output/'transformations.json',transformations)
    write_json(args.output/'generation_metadata.json',{
        'schema_version':1,'package_versions':versions,
        'runtime':{'python':platform.python_version(),'implementation':platform.python_implementation(),
                   'operating_system':platform.system(),'release':platform.release(),'architecture':platform.machine()},
        'installed_reference_source_sha256':source_hashes,
        'mpmath_decimal_precision':mp.mp.dps,'tolerances':TOLERANCES,'optimizer_settings':SETTINGS,
        'counts':{'fixed_positive_frequency':len(fixed['fixed_cases']),
                  'population_only':len(fixed['population_only_cases']),
                  'synthetic_histories':len(fit['histories']),'synthetic_fits':1,
                  'reference_optimizer_starts':len(STARTS),'independent_optimizer_starts':1},
        'oracle_scope':'Likelihood values use installed Lifetimes and 80-digit equation 1. Finite means use exact rational equation 3 or 5 and installed Lifetimes where valid. q=1 conditional means are source-equation keys, not Lifetimes agreement. Unbounded expectations require refusal. No invalid-input, solver-failure or extreme-overflow implementation keys are claimed.',
        'validation':{'all_fixed_likelihoods':'Lifetimes one-row NLL, 80-digit log-gamma equation, SciPy beta-prime logpdf',
                      'all_fixed_means':'Exact rational equations with explicit finite-mean domain; valid reference means crosschecked',
                      'all_fitted_means':'Exact rational posterior means at both optima',
                      'fit_objectives':'Independent SciPy beta-prime objective and 80-digit source-equation sum',
                      'stationarity':'80-digit source-equation analytic score at both optima; positive independent log-coordinate NLL Hessian'}})
    print(json.dumps({'generated':True,'fixed':len(fixed['fixed_cases']),'histories':len(fit['histories']),
                      'reference_runs':[r['success'] for r in fit['reference_runs']],
                      'parameters':fit['reference_parameters'],'independent_success':fit['independent_run']['success']}))

if __name__=='__main__':
    main()
