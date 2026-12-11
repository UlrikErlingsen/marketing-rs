#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Generate fixed beta-binomial numerical references without target dependencies."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import warnings

# Limit external numeric thread pools before importing numerical packages.
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import mpmath as mp
import numpy as np
import scipy
from scipy.stats import beta, betabinom

mp.mp.dps = 90

BASE = Path(__file__).resolve().parent
TOLS = json.loads((BASE / 'tolerances.json').read_text())['outputs']
VERSIONS = {'numpy': '2.5.4', 'scipy': '1.18.1', 'mpmath': '1.3.0'}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def m(x):
    # A Python float is converted to its exact binary64 value, not its decimal spelling.
    return mp.mpf(x)


def dec(x):
    return mp.nstr(x, 72)


def stable(fn):
    with mp.workdps(90):
        low = fn()
    with mp.workdps(130):
        high = fn()
        err = abs(low-high) / max(abs(high), mp.mpf('1e-10000'))
        if not err < mp.mpf('1e-60'): raise AssertionError(('precision instability', dec(err)))
    return high


def finite_record(raw, high, tol, probability=False):
    raw = float(raw)
    if not mp.isfinite(high): raise AssertionError('nonfinite independent value')
    if not math.isfinite(raw):
        return {'value': None, 'status': 'nonfinite_reference', 'qualified': False,
                'independent_decimal': dec(high)}
    if probability and not 0 <= raw <= 1:
        return {'value': None, 'status': 'invalid_reference_probability', 'qualified': False,
                'independent_decimal': dec(high)}
    with mp.workdps(90):
        err = abs(m(raw)-high)
        good = err <= m(tol['atol']) + m(tol['rtol'])*abs(high)
        rel = err/abs(high) if high else mp.mpf(0) if raw == 0 else mp.inf
    status = 'qualified' if good else 'reference_disagreement'
    if probability and raw == 0 and high > 0:
        status = 'numerical_underflow'
        good = False
    elif probability and 0 < raw < sys.float_info.min and not good:
        status = 'subnormal_precision_loss'
    return {'value': raw, 'status': status,
            'qualified': bool(good), 'independent_decimal': dec(high),
            'absolute_error': dec(err), 'relative_error': dec(rel) if mp.isfinite(rel) else None}


def logmass(a, b, N, k):
    if N == 0:
        if k != 0: raise AssertionError('k must be zero when N is zero')
        return mp.mpf(0)
    a,b=m(a),m(b)
    return (mp.loggamma(N+1)-mp.loggamma(k+1)-mp.loggamma(N-k+1)
            +mp.loggamma(a+k)+mp.loggamma(b+N-k)-mp.loggamma(a+b+N)
            -mp.loggamma(a)-mp.loggamma(b)+mp.loggamma(a+b))


def moments(a,b,N=None):
    a,b=m(a),m(b); z=a+b
    return (a/z,a*b/(z*z*(z+1))) if N is None else (N*a/z,N*a*b*(z+N)/(z*z*(z+1)))


def cdf_high(x,a,b,upper=False):
    if x == 0: return mp.mpf(1 if upper else 0)
    if x == 1: return mp.mpf(0 if upper else 1)
    # Direct complementary-tail integral avoids subtracting from one.
    return mp.betainc(m(b),m(a),0,1-m(x),regularized=True) if upper else mp.betainc(m(a),m(b),0,m(x),regularized=True)


def fraction_pair(x):
    return {'numerator': str(x.numerator), 'denominator': str(x.denominator)}


def rational_checks(a,b,N,ks):
    if not (a.is_integer() and b.is_integer()): return None
    aa,bb=int(a),int(b)
    if a==b==1:
        masses={str(k):Fraction(1,N+1) for k in ks}
    elif N<=20 and aa+bb<=500:
        def rising(x,n):
            v=1
            for i in range(n): v*=x+i
            return v
        masses={str(k):Fraction(math.comb(N,k)*rising(aa,k)*rising(bb,N-k),rising(aa+bb,N)) for k in ks}
    else:
        return None
    z=aa+bb
    mu=Fraction(aa,z); var=Fraction(aa*bb,z*z*(z+1))
    out={'posterior_mean':fraction_pair(mu),'posterior_variance':fraction_pair(var),
         'predictive_mean':fraction_pair(N*mu),
         'predictive_variance':fraction_pair(Fraction(N*aa*bb*(z+N),z*z*(z+1))),
         'pmf':{k:fraction_pair(v) for k,v in masses.items()}}
    with mp.workdps(90):
        for k,v in masses.items():
            truth=mp.mpf(v.numerator)/v.denominator
            if not abs(mp.exp(logmass(a,b,N,int(k)))-truth) < mp.mpf('1e-70')*truth: raise AssertionError('logmass mismatch')
    return out


def bounded_sum(a,b,N):
    xs=np.arange(N+1,dtype=np.int64)
    ps=betabinom.pmf(xs,N,a,b)
    if not (np.isfinite(ps).all() and (ps>=0).all()): raise AssertionError('invalid pmf array')
    total=math.fsum(float(x) for x in ps)
    mean=math.fsum(int(k)*float(p) for k,p in zip(xs,ps))
    true_mean,true_var=[stable(lambda i=i: moments(a,b,N)[i]) for i in (0,1)]
    variance=math.fsum((int(k)-float(true_mean))**2*float(p) for k,p in zip(xs,ps))
    with mp.workdps(90):
        aa,bb=m(a),m(b)
        w=mp.beta(aa,bb+N)/mp.beta(aa,bb)
        weights=[w]
        for k in range(N):
            w=w*(N-k)*(aa+k)/((k+1)*(bb+N-k-1)); weights.append(w)
        sm=mp.fsum(weights); mm=mp.fsum(k*w for k,w in enumerate(weights))
        vv=mp.fsum((k-true_mean)**2*w for k,w in enumerate(weights))
        if not abs(sm-1)<mp.mpf('1e-70'): raise AssertionError('recurrence sum mismatch')
        if not abs(mm-true_mean)<mp.mpf('1e-65')*max(1,abs(true_mean)): raise AssertionError('recurrence mean mismatch')
        if not abs(vv-true_var)<mp.mpf('1e-65')*max(1,abs(true_var)): raise AssertionError('recurrence var mismatch')
    return {'term_count':N+1,'normalization':finite_record(total,mp.mpf(1),TOLS['normalization']),
            'mean':finite_record(mean,true_mean,TOLS['summed_moment']),
            'variance':finite_record(variance,true_var,TOLS['summed_moment']),
            'independent_recurrence_sum':dec(sm),'independent_recurrence_mean':dec(mm),
            'independent_recurrence_variance':dec(vv),'independent_recurrence_dps':90}


def run_case(c):
    alpha,beta0=float(c['alpha']),float(c['beta'])
    s,n,N=c['s'],c['n'],c['N']
    if not (0<=s<=n and N>=0 and all(type(v) is int for v in [s,n,N])): raise AssertionError('invalid counts')
    if not (max(s,n,N)<2**53 and alpha>0 and beta0>0): raise AssertionError('out-of-range inputs')
    a,b=alpha+s,beta0+(n-s)
    if not math.isfinite(a+b): raise AssertionError('nonfinite posterior sum')
    out={'id':c['id'],'group':c['group'],'posterior':{'a':a,'b':b},'predictive':{'N':N,'masses':[]}}
    # Exact rational addition independently verifies the rounded posterior parameters.
    exact_a=Fraction.from_float(alpha)+s; exact_b=Fraction.from_float(beta0)+n-s
    if not (a==float(exact_a) and b==float(exact_b)): raise AssertionError('exact rational rounding mismatch')
    out['posterior']['update_exact_rational']={'a':fraction_pair(exact_a),'b':fraction_pair(exact_b)}
    for label,raws,number in [('posterior',beta.stats(a,b,moments='mv'),None),('predictive',betabinom.stats(N,a,b,moments='mv'),N)]:
        for i,key in enumerate(['mean','variance']):
            high=stable(lambda i=i: moments(a,b,number)[i])
            out[label][key]=finite_record(raws[i],high,TOLS['moment'])
    for k in c['ks']:
        high_log=stable(lambda:logmass(a,b,N,k))
        high_p=stable(lambda:mp.exp(logmass(a,b,N,k)))
        rawlog=float(betabinom.logpmf(k,N,a,b)); rawp=float(betabinom.pmf(k,N,a,b))
        lp=finite_record(rawlog,high_log,TOLS['logpmf'])
        pm=finite_record(rawp,high_p,TOLS['pmf'],True)
        if rawp==0 and high_p>0:
            if not high_log < mp.log(m(float.fromhex('0x0.0000000000001p-1022'))): raise AssertionError('unexpected zero raw pmf')
            pm['status']='numerical_underflow'; pm['qualified']=False
            pm['rule']='Zero is a double precision underflow observation, not a mathematical zero. Compare finite logPMF or return an explicit underflow status.'
        out['predictive']['masses'].append({'k':k,'pmf':pm,'logpmf':lp})
    if c['interval']:
        cov=float(c['coverage']); qlo=(1-cov)/2; qhi=(1+cov)/2
        lo,hi=[float(x) for x in beta.ppf([qlo,qhi],a,b)]
        points=[]
        for label,x,q,upper in [('lower',lo,qlo,False),('upper',hi,1-qhi,True)]:
            hp=stable(lambda:cdf_high(x,a,b,upper))
            p_raw=beta.sf(x,a,b) if upper else beta.cdf(x,a,b)
            residual=abs(hp-m(q)); passed=residual<=m(TOLS['interval_tail_residual']['atol'])
            points.append({'endpoint':label,'value':x,'requested_tail':q,
                           'tail_function':'sf' if upper else 'cdf',
                           'tail_at_recorded_endpoint':finite_record(p_raw,hp,TOLS['cdf_or_sf'],True),
                           'independent_tail_residual':dec(residual),
                           'qualified':bool(passed),'status':'qualified' if passed else 'endpoint_resolution_loss'})
        coverage_high=stable(lambda:cdf_high(hi,a,b)-cdf_high(lo,a,b))
        coverage_raw=float(beta.cdf(hi,a,b)-beta.cdf(lo,a,b))
        out['posterior']['interval']={'coverage_requested':cov,'q_lower':qlo,'q_upper':qhi,'endpoints':points,
          'coverage_at_recorded_endpoints':finite_record(coverage_raw,coverage_high,TOLS['cdf_or_sf'],True),
          'coverage_request_residual':dec(abs(coverage_high-m(cov))),
          'qualified':all(x['qualified'] for x in points),
          'endpoint_comparison_tolerance':'interval_endpoint, plus the independent tail residual criterion'}
        if not all(x['qualified'] for x in points):
            out['posterior']['interval']['note']='The recorded double endpoints do not attain requested tail coverage. Do not certify interval coverage from coordinate closeness alone.'
    else:
        out['posterior']['interval']={'status':'not_evaluated','reason':'Large or numerical scalar case; no claim about interval accuracy at these parameters.'}
    out['posterior']['tail_probabilities']=[]
    for x in c['cdf_x']:
        high_c=stable(lambda:cdf_high(x,a,b)); high_s=stable(lambda:cdf_high(x,a,b,True))
        out['posterior']['tail_probabilities'].append({'x':x,
          'cdf':finite_record(beta.cdf(x,a,b),high_c,TOLS['cdf_or_sf'],True),
          'sf':finite_record(beta.sf(x,a,b),high_s,TOLS['cdf_or_sf'],True)})
    out['predictive']['exact_fraction']=rational_checks(a,b,N,c['ks'])
    out['predictive']['full_pmf_check']=bounded_sum(a,b,N) if N<=1000 else {'status':'not_evaluated','reason':'N>1000; scalar checks only; no probability array allocated.'}
    return out


def identities(inputs,outputs):
    byid={c['id']:c for c in outputs}
    result=[]
    for pair in (1,2,3):
        l=byid[f'mirror_{pair}_0']; r=byid[f'mirror_{pair}_1']
        for x,y in zip(l['predictive']['masses'],reversed(r['predictive']['masses'])):
            err=abs(x['pmf']['value']-y['pmf']['value'])
            if err>5e-10*max(x['pmf']['value'],y['pmf']['value']): raise AssertionError('symmetry mismatch')
        result.append({'identity':'predictive_symmetry','cases':[l['id'],r['id']],'passed':True})
    for alpha,beta0,batches in [(Fraction(1,2),Fraction(5),[(0,0),(0,5),(4,7)]),(Fraction(1,10),Fraction(1,10),[(1,5),(7,20),(0,1)]),(Fraction(100),Fraction(20),[(5,5),(0,5),(41,100)])]:
        aa,bb=alpha,beta0
        for s,n in batches: aa+=s; bb+=n-s
        total_s=sum(s for s,n in batches); total_n=sum(n for s,n in batches)
        if not (aa==alpha+total_s and bb==beta0+total_n-total_s): raise AssertionError('associativity mismatch')
        result.append({'identity':'exact_update_associativity','alpha':fraction_pair(alpha),'beta':fraction_pair(beta0),'batches':[{'s':s,'n':n} for s,n in batches],'a':fraction_pair(aa),'b':fraction_pair(bb),'passed':True,'note':'Exact rational identity. Binary64 batch accumulation may differ from count aggregation by rounding.'})
    zeros=[c['id'] for c in inputs['cases'] if c['n']==0]
    result.append({'identity':'zero_observations_preserve_prior','cases':zeros,'passed':all(byid[c['id']]['posterior']['a']==c['alpha'] and byid[c['id']]['posterior']['b']==c['beta'] for c in inputs['cases'] if c['n']==0)})
    zs=[c for c in inputs['cases'] if c['N']==0]
    result.append({'identity':'zero_future_point_mass','cases':[c['id'] for c in zs],'passed':all(byid[c['id']]['predictive']['masses'][0]['pmf']['value']==1 for c in zs)})
    if not all(x['passed'] for x in result): raise AssertionError('identity check failed')
    return result


def environment():
    modules={'numpy':np,'scipy':scipy,'mpmath':mp}
    hashes={}
    for name in VERSIONS:
        dist=importlib.metadata.distribution(name)
        files=dist.files or []
        record=next(f for f in files if str(f).endswith('.dist-info/RECORD'))
        hashes[name]={'installed_record_sha256':digest(Path(dist.locate_file(record))),
          'module_init_sha256':digest(Path(modules[name].__file__))}
    return {'python_version':platform.python_version(),'python_full_version':sys.version,
      'python_implementation':platform.python_implementation(),'python_binary_sha256':digest(Path(sys.executable).resolve()),
      'numpy_version':np.__version__,'scipy_version':scipy.__version__,'mpmath_version':mp.__version__,
      'os':platform.system(),'os_release':platform.release(),'machine':platform.machine(),
      'macos_version':platform.mac_ver()[0],'byteorder':sys.byteorder,'float_mantissa_bits':sys.float_info.mant_dig,
      'float_max':sys.float_info.max,'float_min_normal':sys.float_info.min,
      'seed':None,'random_sampling':False,'mpmath_global_dps':90,'mpmath_scalar_dps':[90,130],'mpmath_summed_recurrence_dps':90,
      'thread_pool_limits':{k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
      'package_files':hashes,'numeric_calls':['scipy.stats.beta.stats/ppf/cdf/sf','scipy.stats.betabinom.stats/pmf/logpmf','mpmath.loggamma/beta/betainc/exp','fractions.Fraction'],
      'binary64_input_policy':'mpmath sees the exact Python float inputs and rounded posterior shapes. Exact Fraction additions document shape rounding.',
      'scope':'No claim of byte-identical numeric results across other platforms or package builds.'}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args()
    if shutil.disk_usage(args.out.parent).free<40*2**30: raise AssertionError('40 GiB free disk floor')
    for name,v in VERSIONS.items():
        if importlib.metadata.version(name)!=v: raise AssertionError((name,'wrong pinned version'))
    args.out.mkdir(parents=True,exist_ok=True)
    data=json.loads((BASE/'inputs.json').read_text())
    outputs=[]
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always')
        for c in data['cases']+data['numerical_cases']:
            outputs.append(run_case(c))
    # Warning strings may contain machine paths; record categories and counts only.
    warning_counts=dict(Counter(w.category.__name__ for w in ws))
    expected={'schema_version':1,'oracle':'SciPy doubles with independent high-precision and exact-rational evidence',
      'inputs_sha256':digest(BASE/'inputs.json'),'tolerances_sha256':digest(BASE/'tolerances.json'),
      'cases':outputs[:len(data['cases'])],'numerical_cases':outputs[len(data['cases']):],
      'validation_cases':data['validation_cases'],'validation_note':'These statuses express input-domain and reference-certification rules, not executed target behavior or claims that SciPy validates the same contract.',
      'identities':identities(data,outputs),'warning_categories':warning_counts}
    dump(args.out/'expected.json',expected); dump(args.out/'environment.json',environment())
    print(json.dumps({'fixed_cases':len(data['cases']),'numerical_cases':len(data['numerical_cases']),'validation_cases':len(data['validation_cases']),'warnings':warning_counts,'expected_sha256':digest(args.out/'expected.json')}))

if __name__=='__main__': main()
