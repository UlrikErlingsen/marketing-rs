# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright 2026 Ulrik Øhrn Erlingsen
"""Generate original synthetic Pareto/NBD numerical references."""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import importlib.metadata as md
import inspect
import json
import math
from pathlib import Path
import platform
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy.special import gammaln, digamma, logsumexp, roots_legendre
from scipy.optimize import minimize
import mpmath as mp
from lifetimes import ParetoNBDFitter
import lifetimes.fitters.pareto_nbd_fitter as package_module

PIN = 'bd3ae6e13bc82b46fca7ce93130b2cfce4e8d7cf'
PIN_HASH = '697f99183a25d44bde4f692b8f1d14c06c2cfa5cdb633f1703891fa357b362da'
SEED = 2026110904
OUT_NAMES = ('log_likelihood','probability_active','expected_purchases')

def write(out, name, data):
    (out/name).write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')

def raw_number(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            value = float(np.asarray(call()).reshape(-1)[0])
            status = 'finite' if math.isfinite(value) else ('nan' if math.isnan(value) else ('positive_infinity' if value>0 else 'negative_infinity'))
        except Exception as e:
            value, status = None, type(e).__name__
    return {'value':value if value is not None and math.isfinite(value) else None,
            'status':status,'warning_types':sorted(set(type(w.message).__name__ for w in caught))}

def raw_case(p, row):
    x,tx,T,h = (row[k] for k in ('x','tx','T','h'))
    fitter = ParetoNBDFitter(penalizer_coef=0)
    fitter.params_ = pd.Series(p,index=['r','alpha','s','beta'])
    return dict(zip(OUT_NAMES,[raw_number(lambda: fitter._conditional_log_likelihood(p,x,tx,T)),
        raw_number(lambda: fitter.conditional_probability_alive(x,tx,T)),
        raw_number(lambda: fitter.conditional_expected_number_of_purchases_up_to_time(h,x,tx,T))]))

def high_precision(p, row, digits=70, alternate=False):
    with mp.workdps(digits):
        r,a,s,b = map(mp.mpf,p)
        x = row['x']
        tx,T,h = (mp.mpf(row[k]) for k in ('tx','T','h'))
        q = r+x
        logA = -q*mp.log(a+T)-s*mp.log(b+T)
        if tx == T:
            D = mp.mpf(0)
        elif alternate:
            # Direct time-coordinate quadrature, distinct from logarithmic coordinates.
            offset=-q*mp.log(a+tx)-(s+1)*mp.log(b+tx)
            f = lambda u: mp.exp(-q*mp.log(a+u)-(s+1)*mp.log(b+u)-offset)
            D = s*mp.exp(offset)*(T-tx)*mp.quad(lambda v:f(tx+(T-tx)*v),[0,mp.mpf("0.5"),1])
        else:
            # Positive integral in logarithmic coordinates. Never uses hyp2f1.
            c = min(a,b)+tx
            end = mp.log1p((T-tx)/c)
            offset=-q*mp.log(a+tx)-(s+1)*mp.log(b+tx)+mp.log(c)
            f = lambda v: mp.exp(-q*mp.log(a+tx+c*mp.expm1(v))-(s+1)*mp.log(b+tx+c*mp.expm1(v))+mp.log(c)+v-offset)
            D = s*mp.exp(offset)*mp.quad(f,[0,end/4,end/2,3*end/4,end])
        A = mp.exp(logA)
        active = A/(A+D)
        ll = r*mp.log(a)+s*mp.log(b)+mp.loggamma(q)-mp.loggamma(r)+mp.log(A+D)
        B = b+T
        z = mp.log1p(h/B)
        exposure = B*z if s == 1 else B*mp.expm1((1-s)*z)/(1-s)
        purchases = active*q/(a+T)*exposure
        values = (ll,active,purchases)
        result = {k:mp.nstr(v,62) for k,v in zip(OUT_NAMES,values)}
        if a == b:
            power = q+s
            exactD = s/(power)*((a+tx)**(-power)-(a+T)**(-power))
            result['equal_rate_relative_integral_error'] = mp.nstr(abs(D-exactD)/max(abs(exactD),mp.mpf('1e-200')),10)
        if alternate:
            # Direct positive finite exposure integral supplies another check at s=1.
            e2=h*mp.quad(lambda v:(B/(B+h*v))**s,[0,mp.mpf("0.5"),1]) if h else mp.mpf(0)
            result['exposure_relative_error']=mp.nstr(abs(e2-exposure)/max(abs(exposure),mp.mpf('1e-200')),10)
        return result

def cases():
    # Six parameter families by eight histories. All times are original synthetic values.
    params = [
        [0.8,2.0,0.6,8.0], [1.4,7.0,1.0,3.0],
        [2.1,4.0,1.8,4.0], [0.45,5.0,1-1e-10,5.0*(1+1e-12)],
        [1.1,5.0,1+1e-10,5.0*(1-1e-12)], [3.0,0.015,0.2,0.04]]
    histories = [(0,0,0.001,0),(0,0,20,12),(1,0.0003,0.001,0.00001),
        (4,8,8,5),(3,7.999999999,8,1e-8),(8,3,40,10000),
        (2,0.02,500,0.01),(25,14,20,30)]
    data=[]
    for j,p in enumerate(params):
        for k,(x,tx,T,h) in enumerate(histories):
            data.append({'id':f'f{j+1:02d}_h{k+1:02d}','parameters':p,'x':x,'tx':tx,'T':T,'h':h})
    for k in (1e-6,1e6):
        row=dict(data[1]); row['id']=f'scale_{k:g}'; row['scale_of']='f01_h02'; row['scale_factor']=k
        row['parameters']=[params[0][0],params[0][1]*k,params[0][2],params[0][3]*k]
        for name in ('tx','T','h'): row[name]*=k
        data.append(row)
    for k in (1e-300,1e308):
        data.append({'id':f'extreme_scale_{k:g}','parameters':[1.2,k,0.7,k],'x':2,'tx':k/2,'T':k,'h':k})
    return data

def synthetic():
    rng = np.random.Generator(np.random.PCG64(SEED))
    # Every customer draws lambda, mu, lifetime, T, then interarrival times.
    # Acquisition at zero is conditioned on and excluded from all repeat counts.
    rows=[]
    for i in range(1000):
        lam = rng.gamma(0.9,1/2.5)
        mu = rng.gamma(0.8,1/7.0)
        lifetime = rng.exponential(1/mu)
        T = rng.uniform(4,40)
        stop=min(lifetime,T)
        t=0.0; tx=0.0; x=0
        while True:
            t += rng.exponential(1/lam)
            if t > stop: break
            x+=1; tx=t
        rows.append({'id':i,'x':x,'tx':tx,'T':T})
    return rows

def independent_objective(logp, rows, order=96, score=False):
    r,a,s,b = np.exp(logp)
    x,tx,T = rows
    z,w=roots_legendre(order)
    u=tx[:,None]+(T-tx)[:,None]*(z+1)/2
    logw=np.log(w)[None,:]+np.log((T-tx)/2)[:,None]
    q=r+x
    la=-q*np.log(a+T)-s*np.log(b+T)
    ld=np.log(s)-q[:,None]*np.log(a+u)-(s+1)*np.log(b+u)+logw
    all_terms=np.concatenate([la[:,None],ld],axis=1)
    normalizer=logsumexp(all_terms,axis=1)
    lc=r*np.log(a)+s*np.log(b)+gammaln(q)-gammaln(r)
    objective=-float(np.sum(lc+normalizer))
    if not score:return objective
    common=np.stack([r*(np.log(a)+digamma(q)-digamma(r)),np.full_like(x,r),np.full_like(x,s*np.log(b)),np.full_like(x,s)],axis=1)
    sa=np.stack([-r*np.log(a+T),-q*a/(a+T),-s*np.log(b+T),-s*b/(b+T)],axis=1)
    sd=np.stack([-r*np.log(a+u),-q[:,None]*a/(a+u),1-s*np.log(b+u),-(s+1)*b/(b+u)],axis=2)
    weights=np.exp(all_terms-normalizer[:,None])
    gradient=-np.sum(common+weights[:,0,None]*sa+np.sum(weights[:,1:,None]*sd,axis=1),axis=0)
    return objective,gradient

def fit_data(data,out):
    arrays=tuple(np.array([v[k] for v in data],dtype=float) for k in ('x','tx','T'))
    x,tx,T=arrays
    scale=1/max(T)
    starts=[[0.8,2.0,0.7,7.0],[1.5,4.0,1.5,12.0],[0.4,1.0,0.4,3.0],[2.5,7.0,0.9,10.0]]
    attempts=[]
    original=package_module.minimize
    captured=[]
    def record(*args,**kwargs):
        result=original(*args,**kwargs)
        captured.append(result)
        return result
    package_module.minimize=record
    try:
        for idx,start in enumerate(starts):
            scaled=[start[0],start[1]*scale,start[2],start[3]*scale]
            f=ParetoNBDFitter(penalizer_coef=0)
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always')
                f.fit(x,tx,T,initial_params=scaled,fit_method='Nelder-Mead',tol=1e-10,maxiter=4000,maxfev=8000,xatol=1e-10,fatol=1e-9)
            result=captured[-1]
            p=f.params_.to_numpy()
            objective,grad=independent_objective(np.log(p),arrays,192,True)
            attempts.append({'id':idx,'natural_start':start,'scaled_natural_start':scaled,'scaled_log_start':np.log(scaled).tolist(),
                'success':bool(result.success),'status':int(result.status),'message':str(result.message),
                'iterations':int(result.nit),'evaluations':int(result.nfev),'parameters':p.tolist(),
                'package_scaled_objective':float(result.fun),'unscaled_total_negative_log_likelihood':objective,
                'independent_log_score':grad.tolist(),'log_score_infinity_norm':float(max(abs(grad))),
                'warning_types':sorted(set(type(v.message).__name__ for v in ws))})
    finally: package_module.minimize=original
    eligible=[v for v in attempts if v['success'] and v['log_score_infinity_norm']<1e-4 and math.isfinite(v['unscaled_total_negative_log_likelihood'])]
    if not eligible:
        write(out,'fit.json',{'status':'refused_no_qualified_package_optimum','attempts':attempts})
        raise RuntimeError('no qualified package optimum')
    best=min(eligible,key=lambda v:v['package_scaled_objective'])
    independent=[]
    for start in starts:
        res=minimize(lambda lp:independent_objective(lp,arrays,96,True),np.log(start),jac=True,method='L-BFGS-B',
            bounds=[(-12,12)]*4,options={'maxiter':600,'maxfun':1200,'gtol':1e-8,'ftol':1e-15,'maxls':40})
        val,grad=independent_objective(res.x,arrays,192,True)
        independent.append({'natural_start':start,'log_start':np.log(start).tolist(),'success':bool(res.success),
            'status':int(res.status),'message':str(res.message),'parameters':np.exp(res.x).tolist(),
            'objective':val,'log_score':grad.tolist(),'log_score_infinity_norm':float(max(abs(grad))),
            'iterations':int(res.nit),'evaluations':int(res.nfev)})
    good=[v for v in independent if v['success'] and v['log_score_infinity_norm']<1e-4]
    if not good: raise RuntimeError('independent optimum unqualified')
    ref=min(good,key=lambda v:v['objective'])
    lp=np.log(ref['parameters']); step=1e-4
    hess=np.column_stack([(independent_objective(lp+np.eye(4)[j]*step,arrays,192,True)[1]-independent_objective(lp-np.eye(4)[j]*step,arrays,192,True)[1])/(2*step) for j in range(4)])
    eigen=np.linalg.eigvalsh((hess+hess.T)/2)
    if min(eigen)<=0: raise RuntimeError('independent Hessian not positive definite')
    p=best['parameters']
    # A deliberately exhausted attempt must be retained and never selected.
    captured=[]; package_module.minimize=record
    try:
        f=ParetoNBDFitter(0)
        f.fit(x,tx,T,initial_params=[1,scale,1,scale],maxiter=1,maxfev=5,tol=1e-10)
        failed=captured[-1]
        failure={'success':bool(failed.success),'status':int(failed.status),'message':str(failed.message),
            'parameters_scaled':failed.x.tolist(),'objective_scaled':float(failed.fun),'selected':False}
    finally:package_module.minimize=original
    # Full independent high precision objective, separate from scipy and package special functions.
    ll=mp.mpf(0)
    with mp.workdps(60):
        ll=mp.fsum(mp.mpf(high_precision(p,{**row,'h':0},60)['log_likelihood']) for row in data)
        hp_total=mp.nstr(-ll,52)
    checks=[]
    for i in [0,1,2,3,10,50,100,250,500,750,999]:
        row={**data[i],'h':12.0}
        hp=high_precision(p,row)
        raw=raw_case(p,row)
        for key in OUT_NAMES:
            hv=float(hp[key]); rv=raw[key]['value']
            tolerance=json.loads((Path(__file__).parent/'tolerances.json').read_text())['fit']['predictions']
            raw[key]['qualified']=rv is not None and abs(rv-hv)<=tolerance['absolute']+tolerance['relative']*abs(hv)
            raw[key]['absolute_error']=abs(rv-hv) if rv is not None else None
        checks.append({'row':i,'h':12.0,'independent':hp,'raw_package':raw})
    # Replicate first 16 input rows 1..3 times and compare weighted likelihood.
    weights=np.array([1+i%3 for i in range(16)])
    subset=tuple(v[:16] for v in arrays)
    rowll=ParetoNBDFitter._conditional_log_likelihood(p,*subset)
    weighted=-float(np.dot(weights,rowll)); repeated=-float(np.sum(np.repeat(rowll,weights)))
    pkg_normalized=float(ParetoNBDFitter._negative_log_likelihood(p,*subset,weights,0))
    k=7.0; scaledp=[p[0],p[1]*k,p[2],p[3]*k]
    scaled_ll=ParetoNBDFitter._conditional_log_likelihood(scaledp,subset[0],subset[1]*k,subset[2]*k)
    jacobian_error=float(max(abs(scaled_ll-rowll+subset[0]*np.log(k))))
    repeats=tuple(np.repeat(v,weights) for v in subset)
    repeated_package=float(ParetoNBDFitter._negative_log_likelihood(p,*repeats,np.ones(sum(weights)),0))
    with mp.workdps(70):
        weighted_hp=mp.nstr(-mp.fsum(int(w)*mp.mpf(high_precision(p,{**row,'h':0})['log_likelihood']) for w,row in zip(weights,data[:16])),60)
    score_finite_differences=[]
    for delta in (1e-4,1e-5):
        fd=np.array([(independent_objective(lp+np.eye(4)[j]*delta,arrays,192)-independent_objective(lp-np.eye(4)[j]*delta,arrays,192))/(2*delta) for j in range(4)])
        analytic=independent_objective(lp,arrays,192,True)[1]
        score_finite_differences.append({'step':delta,'central_objective_score':fd.tolist(),'analytic_score':analytic.tolist(),'max_absolute_difference':float(max(abs(fd-analytic)))})
    result={'status':'qualified_local_stationary_optimum','selected_attempt':best['id'],'parameters':p,'attempts':attempts,
        'deliberately_exhausted_attempt':failure,'independent_attempts':independent,'independent_selected':ref,
        'independent_score_finite_differences':score_finite_differences,'independent_hessian_eigenvalues':eigen.tolist(),'independent_hessian_condition':float(max(eigen)/min(eigen)),
        'independent_full_high_precision_negative_log_likelihood':hp_total,
        'quadrature_order_objective_difference':abs(independent_objective(lp,arrays,96)-independent_objective(lp,arrays,192)),
        'package_vs_independent_parameter_max_relative_error':float(max(abs(np.array(p)/np.array(ref['parameters'])-1))),
        'scale_time':float(scale),'scaled_objective_correction':float(np.sum(x)*np.log(scale)),
        'fitted_predictions':checks,
        'transformations':{'integer_weights':weights.tolist(),'weighted_total_nll':weighted,'repeated_total_nll':repeated,'independent_high_precision_weighted_nll':weighted_hp,'package_repeated_objective':repeated_package,
            'package_normalized_nll':pkg_normalized,'weights_mean':float(weights.mean()),
            'time_factor':k,'maximum_log_likelihood_jacobian_error':jacobian_error},
        'solver':{'package':'Nelder-Mead','package_bounds':'none; nonpositive natural parameters give infinity',
            'penalty':0,'tol':1e-10,'maxiter':4000,'maxfev':8000,'xatol':1e-10,'fatol':1e-9,
            'independent':'L-BFGS-B, analytic score of positive Gauss-Legendre integral',
            'independent_log_bounds':[-12,12],'independent_maxiter':600,'independent_maxfun':1200,
            'independent_gtol':1e-8,'independent_ftol':1e-15,'independent_maxls':40}}
    write(out,'fit.json',result)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if hashlib.sha256(Path(inspect.getfile(package_module)).read_bytes()).hexdigest()!=PIN_HASH:
        raise AssertionError('pinned package hash mismatch')
    tol=json.loads((Path(__file__).parent/'tolerances.json').read_text())
    inputs=cases();write(out,'fixed-input.json',inputs)
    expected=[]
    for row in inputs:
        p=row['parameters']; hp=high_precision(p,row,70); hp2=high_precision(p,row,95,True); raw=raw_case(p,row)
        errors={}
        for key in OUT_NAMES:
            with mp.workdps(100): errors[key]=mp.nstr(abs(mp.mpf(hp[key])-mp.mpf(hp2[key])),8)
            rv=raw[key]['value'];hv=float(hp[key]); t=tol['fixed'][key]
            raw[key]['qualified']=rv is not None and abs(rv-hv)<=t['absolute']+t['relative']*abs(hv)
            raw[key]['absolute_error']=abs(rv-hv) if rv is not None else None
        expected.append({'id':row['id'],'independent':hp,'independent_crosscheck':hp2,'precision_absolute_difference':errors,'raw_package':raw})
    write(out,'fixed-expected.json',expected)
    rows=synthetic();write(out,'fit-input.json',rows)
    write(out,'simulation.json',{'seed':SEED,'generator':'NumPy Generator PCG64','customers':1000,'parameters':[0.9,2.5,0.8,7.0],
        'draw_order':'For each customer: gamma lambda shape r scale 1/alpha, gamma mu shape s scale 1/beta, exponential lifetime scale 1/mu, uniform T in [4,40), exponential purchase interarrivals scale 1/lambda until first draw beyond min(lifetime,T). The overshoot draw is consumed.',
        'acquisition':'Conditioned on acquisition at time zero; acquisition excluded. All rows, including zero repeats, retained.',
        'zero_repeat_count':sum(v['x']==0 for v in rows),'maximum_repeat_count':max(v['x'] for v in rows)})
    print('fixed cases complete; starting bounded fit',flush=True)
    fit_data(rows,out)
    write(out,'runtime.json',{'python':platform.python_version(),'python_build':list(platform.python_build()),'compiler':platform.python_compiler(),
        'system':platform.system(),'machine':platform.machine(),'macos':platform.mac_ver()[0],
        'packages':{k:md.version(k) for k in ['Lifetimes','numpy','scipy','autograd','mpmath','pandas','dill','python-dateutil','pytz','tzdata','six'] if _installed(k)},
        'thread_pools':{k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')},
        'lifetimes_commit':PIN,'pareto_source_sha256':PIN_HASH})
    print('complete',flush=True)

def _installed(name):
    try:md.version(name);return True
    except md.PackageNotFoundError:return False

if __name__=='__main__':main()
