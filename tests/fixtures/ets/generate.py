"""Fresh synthetic known-state additive ETS references. No external input data."""
import os
POOL_KEYS = ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')
for key in POOL_KEYS:
    os.environ[key] = '1'
import argparse
import copy
from fractions import Fraction as F
import hashlib
import importlib.metadata as md
import json
import math
from pathlib import Path
import random
import shutil
import stat
import sys
import warnings
import numpy as np
from scipy.optimize import minimize
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from threadpoolctl import threadpool_info, threadpool_limits

EPS = 1e-4
SPAN = 1 - 2 * EPS
HERE = Path(__file__).resolve().parent

# Every immutable file copied into a regenerated bundle. Generated JSON is
# deliberately absent: it is recomputed below rather than trusted as input.
STATIC_INPUTS = (
    'LICENSE',
    'LICENSE-APACHE',
    'LICENSE-MIT',
    'METHODS.md',
    'README.md',
    'THIRD_PARTY_NOTICES.md',
    'generate.py',
    'licenses/CPython-LICENSE.txt',
    'licenses/formulaic/licenses/LICENSE',
    'licenses/interface_meta/licenses/LICENSE',
    'licenses/narwhals/licenses/LICENSE.md',
    'licenses/numpy/licenses/LICENSE.txt',
    'licenses/numpy/licenses/numpy/_core/include/numpy/libdivide/LICENSE.txt',
    'licenses/numpy/licenses/numpy/_core/src/common/pythoncapi-compat/COPYING',
    'licenses/numpy/licenses/numpy/_core/src/highway/LICENSE',
    'licenses/numpy/licenses/numpy/_core/src/multiarray/dragon4_LICENSE.txt',
    'licenses/numpy/licenses/numpy/_core/src/npysort/x86-simd-sort/LICENSE.md',
    'licenses/numpy/licenses/numpy/_core/src/umath/svml/LICENSE',
    'licenses/numpy/licenses/numpy/fft/pocketfft/LICENSE.md',
    'licenses/numpy/licenses/numpy/linalg/lapack_lite/LICENSE.txt',
    'licenses/numpy/licenses/numpy/ma/LICENSE',
    'licenses/numpy/licenses/numpy/random/LICENSE.md',
    'licenses/numpy/licenses/numpy/random/src/distributions/LICENSE.md',
    'licenses/numpy/licenses/numpy/random/src/mt19937/LICENSE.md',
    'licenses/numpy/licenses/numpy/random/src/pcg64/LICENSE.md',
    'licenses/numpy/licenses/numpy/random/src/philox/LICENSE.md',
    'licenses/numpy/licenses/numpy/random/src/sfc64/LICENSE.md',
    'licenses/numpy/licenses/numpy/random/src/splitmix64/LICENSE.md',
    'licenses/packaging/licenses/LICENSE',
    'licenses/packaging/licenses/LICENSE.APACHE',
    'licenses/packaging/licenses/LICENSE.BSD',
    'licenses/pandas/LICENSE',
    'licenses/patsy/licenses/LICENSE.txt',
    'licenses/python-dateutil/licenses/AUTHORS.md',
    'licenses/python-dateutil/licenses/LICENSE',
    'licenses/pytz/LICENSE.txt',
    'licenses/scipy/LICENSE.txt',
    'licenses/statsmodels-source-BSD-3-Clause.txt',
    'licenses/statsmodels/licenses/LICENSE.txt',
    'licenses/threadpoolctl/licenses/LICENSE',
    'licenses/typing_extensions/licenses/LICENSE',
    'licenses/tzdata/licenses/LICENSE',
    'licenses/tzdata/licenses/licenses/LICENSE_APACHE',
    'licenses/wrapt/licenses/LICENSE',
    'provenance.json',
    'requirements.txt',
    'sources.json',
    'tolerances.json',
    'validate.py',
)
GENERATED_OUTPUTS = frozenset({
    'fixed.json', 'fits.json', 'invalid.json', 'pool-runtime.json', 'fit-outcomes.json', 'manifest.json',
})


def audit_static_inputs(root, expected=STATIC_INPUTS, ignored=GENERATED_OUTPUTS):
    """Return approved regular files after checking the complete source tree."""
    root=Path(root)
    expected=tuple(expected); expected_set=set(expected); allowed=expected_set|set(ignored)
    if len(expected_set)!=len(expected): raise ValueError('Static fixture input inventory has duplicate paths')
    allowed_dirs={parent.as_posix() for name in allowed for parent in Path(name).parents if parent!=Path('.')}
    found={}; unexpected=set(); pending=[root]
    while pending:
        directory=pending.pop()
        try: entries=list(os.scandir(directory))
        except OSError as error: raise ValueError('Cannot inspect static fixture inputs') from error
        for entry in entries:
            path=Path(entry.path); relative=path.relative_to(root); name=relative.as_posix()
            try: metadata=entry.stat(follow_symlinks=False)
            except OSError as error: raise ValueError(f'Cannot inspect static fixture input: {name}') from error
            if stat.S_ISLNK(metadata.st_mode): raise ValueError(f'Symlink is not an allowed static fixture input: {name}')
            if stat.S_ISDIR(metadata.st_mode):
                if '__pycache__' not in relative.parts and name not in allowed_dirs: unexpected.add(name+'/')
                pending.append(path)
            elif stat.S_ISREG(metadata.st_mode):
                if '__pycache__' not in relative.parts: found[name]=metadata
            else: raise ValueError(f'Special entry is not an allowed static fixture input: {name}')
    missing=expected_set-set(found); unexpected.update(set(found)-allowed)
    if missing or unexpected:
        details=[]
        if missing: details.append('missing '+', '.join(sorted(missing)))
        if unexpected: details.append('unexpected '+', '.join(sorted(unexpected)))
        raise ValueError('Static fixture input inventory mismatch: '+'; '.join(details))
    return [(Path(name),found[name]) for name in expected]


def open_static_input(root, relative, expected_metadata):
    """Open one approved source without following a final symlink or replacement."""
    flags=os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0)
    try: descriptor=os.open(root/relative,flags)
    except OSError as error: raise ValueError(f'Cannot safely open static fixture input: {relative.as_posix()}') from error
    try: metadata=os.fstat(descriptor)
    except OSError:
        os.close(descriptor)
        raise
    if not stat.S_ISREG(metadata.st_mode) or not os.path.samestat(expected_metadata,metadata):
        os.close(descriptor)
        raise ValueError(f'Static fixture input changed during validation: {relative.as_posix()}')
    return descriptor


def copy_static_inputs(root, dest, expected=STATIC_INPUTS, ignored=GENERATED_OUTPUTS):
    """Validate and open every source before creating and populating the output."""
    root=Path(root); dest=Path(dest); audited=audit_static_inputs(root,expected,ignored); opened=[]
    try:
        for relative,metadata in audited:
            descriptor=open_static_input(root,relative,metadata)
            try: source=os.fdopen(descriptor,'rb')
            except Exception:
                os.close(descriptor)
                raise
            opened.append((relative,source))
        dest.mkdir(parents=True,exist_ok=False)
        for relative,source in opened:
            target=dest/relative; target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as output:
                shutil.copyfileobj(source,output)
    finally:
        for _,source in opened: source.close()

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple,np.ndarray)): return [clean(v) for v in x]
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (float,np.floating)):
        if not math.isfinite(x): return {'nonfinite': 'nan' if math.isnan(x) else ('+infinity' if x > 0 else '-infinity')}
        return float(x)
    return x

def dump(path, value):
    path.write_text(json.dumps(clean(value),sort_keys=True,indent=2,allow_nan=False)+'\n')

def frac(x):
    return F(str(x))

def physical(z, c):
    i=1; alpha=EPS+SPAN*z[0]; p={'alpha':alpha}
    if c['trend']!='none': p['beta']=alpha*(EPS+SPAN*z[i]); i+=1
    if c['period'] is not None: p['gamma']=(1-alpha)*(EPS+SPAN*z[i]); i+=1
    if c['trend']=='damped_add': p['phi']=.8+.18*z[i]
    return p

def coordinates(p,c):
    z=[(p['alpha']-EPS)/SPAN]
    if c['trend']!='none': z.append((p['beta']/p['alpha']-EPS)/SPAN)
    if c['period'] is not None: z.append((p['gamma']/(1-p['alpha'])-EPS)/SPAN)
    if c['trend']=='damped_add': z.append((p['phi']-.8)/.18)
    return np.array(z)

def model(c):
    kw={'error':'add','trend':None if c['trend']=='none' else 'add',
        'damped_trend':c['trend']=='damped_add','seasonal':None if c['period'] is None else 'add',
        'initialization_method':'known','initial_level':c['initial']['level']}
    if c['trend']!='none': kw['initial_trend']=c['initial']['trend']
    if c['period'] is not None:
        kw['seasonal_periods']=c['period']; kw['initial_seasonal']=c['initial']['seasonal']
    return ETSModel(c['y'],**kw)

def pvector(p): return [p[k] for k in ('alpha','beta','gamma','phi') if k in p]

def recurrence(c, exact=False):
    cv=frac if exact else float
    p={k:cv(v) for k,v in c['parameters'].items()}
    a=p['alpha']; beta=p.get('beta',cv(0)); phi=p.get('phi',cv(1)); gamma=p.get('gamma',cv(0))
    level=cv(c['initial']['level']); trend=cv(c['initial'].get('trend',0))
    seasons=list(map(cv,c['initial'].get('seasonal',[]))); m=len(seasons)
    fitted=[]; residuals=[]; states=[]; seasonal_history=[]
    for t,y in enumerate(c['y']):
        base=level+phi*trend; s=seasons[t%m] if m else cv(0)
        pred=base+s; e=cv(y)-pred; level=base+a*e
        if c['trend']!='none': trend=phi*trend+beta*e
        row=[level]
        if c['trend']!='none': row.append(trend)
        if m:
            seasons[t%m]=s+gamma*e; row.append(seasons[t%m]); seasonal_history.append(seasons.copy())
        fitted.append(pred); residuals.append(e); states.append(row)
    forecasts=[]; powers=cv(0); power=cv(1)
    for h in range(1,c['horizon']+1):
        power*=phi; powers+=power
        forecasts.append(level+trend*powers+(seasons[(len(c['y'])+h-1)%m] if m else cv(0)))
    sse=sum((e*e for e in residuals),cv(0)); variance=sse/len(c['y'])
    final={'level':level}
    if c['trend']!='none': final['trend']=trend
    if m:
        final['seasonal_by_original_phase']=seasons
        final['next_phase']=len(c['y'])%m
        final['seasonal_next_cycle']=[seasons[(len(c['y'])+i)%m] for i in range(m)]
    result={'fitted':fitted,'residuals':residuals,'states':states,'seasonal_history_by_original_phase':seasonal_history,
            'final':final,'forecast':forecasts,'sse':sse,'variance':variance}
    if exact:
        def strings(v):
            if isinstance(v,F): return str(v)
            if isinstance(v,dict): return {k:strings(x) for k,x in v.items()}
            if isinstance(v,list): return [strings(x) for x in v]
            return v
        return strings(result)
    result['loglik']=None if sse==0 else -.5*len(c['y'])*(math.log(2*math.pi)+1+math.log(variance))
    result['likelihood_status']='zero_sse_no_finite_gaussian_maximum' if sse==0 else 'finite'
    return result

def exact_floats(x):
    if isinstance(x,str): return float(F(x))
    if isinstance(x,list): return [exact_floats(v) for v in x]
    if isinstance(x,dict): return {k:exact_floats(v) for k,v in x.items()}
    return x

def maximum_difference(a,b):
    aa=np.asarray(a,dtype=float); bb=np.asarray(b,dtype=float)
    if aa.shape!=bb.shape or not np.all(np.isfinite(aa)) or not np.all(np.isfinite(bb)): return None
    return float(np.max(np.abs(aa-bb))) if aa.size else 0.

def package(c):
    raw={}; caught=[]
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always')
        try:
            m=model(c); r=m.smooth(pvector(c['parameters']))
            raw={'status':'returned','parameter_names':m.param_names,'state_names':m.state_names,
                 'parameters':r.params,'initial_state':r.initial_state}
            for name,fn in [('fitted',lambda:r.fittedvalues),('residuals',lambda:r.resid),('states',lambda:r.states),
                            ('sse',lambda:r.sse),('variance',lambda:r.scale),('loglik',lambda:r.llf),
                            ('forecast',lambda:r.forecast(c['horizon']))]:
                try: raw[name]=fn()
                except Exception as e: raw[name]={'error_type':type(e).__name__,'message':str(e)}
        except Exception as e: raw={'status':'raised','error_type':type(e).__name__,'message':str(e)}
        caught=[{'category':type(w.message).__name__,'message':str(w.message)} for w in ws]
    raw['warnings']=caught
    return clean(raw)

def fixed_cases():
    out=[]
    for ti,trend in enumerate(['none','add','damped_add']):
        for seasonal in [False,True]:
            name=('AN' if trend=='none' else 'AA' if trend=='add' else 'AAd')+('A' if seasonal else 'N')
            base={'id':name+'-interior','trend':trend,'period':4 if seasonal else None,
                  'initial':{'level':2.5},'parameters':{'alpha':.375},'horizon':19,
                  'y':[float(F(((t*17+ti*3)%31)-15,4)) for t in range(23)]}
            if trend!='none': base['initial']['trend']=-.625; base['parameters']['beta']=.125
            if trend=='damped_add': base['parameters']['phi']=.875
            if seasonal:
                base['initial']['seasonal']=[1.5,-.5,2.25,.75]; base['parameters']['gamma']=.25
                base['construction']={'canonical_cycle':[2.25,.75,1.5,-.5],'initial_cycle_starting_phase':2}
            out.append(base)
            low=copy.deepcopy(base); low['id']=name+'-zero-smoothing'; low['parameters']={k:0. for k in base['parameters']}
            if trend=='damped_add': low['parameters']['phi']=1.
            out.append(low)
            high=copy.deepcopy(base); high['id']=name+'-alpha-one'; high['parameters']['alpha']=1.
            if trend!='none': high['parameters']['beta']=1.
            if seasonal:
                high['parameters']['gamma']=0.; high['period']=7
                high['initial']['seasonal']=[2.,-.75,1.25,0.,3.,-.5,1.]
            if trend=='damped_add': high['parameters']['phi']=.999999999999
            out.append(high)
            zero=copy.deepcopy(base); zero['id']=name+'-zero-sse'; zero['parameters']['alpha']=.5
            if trend!='none': zero['parameters']['beta']=.25; zero['initial']['trend']=1.
            if trend=='damped_add': zero['parameters']['phi']=1.
            zero['initial']['level']=4.; zero['y']=[4.+(t+1 if trend!='none' else 0.)+(zero['initial']['seasonal'][t%4] if seasonal else 0.) for t in range(23)]
            out.append(zero)
            for op in ['scale','translate']:
                c=copy.deepcopy(base); c['id']=name+'-'+op; c['law']={'base_id':base['id'],'operation':op,'constant':3.25 if op=='scale' else -7.5}
                if op=='scale':
                    c['y']=[v*3.25 for v in c['y']]; c['initial']={k:[v*3.25 for v in x] if isinstance(x,list) else x*3.25 for k,x in c['initial'].items()}
                else: c['y']=[v-7.5 for v in c['y']]; c['initial']['level']-=7.5
                out.append(c)
            c=copy.deepcopy(base); c['id']=name+'-complement-boundary'; c['parameters']['alpha']=0.
            if trend!='none': c['parameters']['beta']=0.
            if seasonal:
                c['parameters']['gamma']=1.; c['period']=7; c['initial']['seasonal']=[-.25,1.,3.5,-1.,.5,2.,-.75]
            if trend=='damped_add': c['parameters']['phi']=1.
            out.append(c)
    for c in out:
        if 'construction' in c and not c['id'].endswith('-interior'): c.pop('construction')
    for c in list(out):
        if c['trend']=='damped_add' and c['id'].endswith('-interior'):
            q=copy.deepcopy(c); q['id']=q['id'].replace('-interior','-near-unit-damping'); q['parameters']['phi']=.999999999999; out.append(q)
        if c['period'] is not None and c['trend'] in ['none','add'] and c['id'].endswith('-interior'):
            q=copy.deepcopy(c); q['id']=q['id'].replace('-interior','-upper-innovation-bounds'); q['parameters']['gamma']=1-q['parameters']['alpha']
            if q['trend']=='add': q['parameters']['beta']=q['parameters']['alpha']
            out.append(q)
    return out

def objective_gradient(z,c):
    """Forward sensitivities of independently written innovation recurrence."""
    k=len(z); p=physical(z,c); a=p['alpha']; b=p.get('beta',0.); g=p.get('gamma',0.); phi=p.get('phi',1.)
    da=np.zeros(k); da[0]=SPAN; db=np.zeros(k); dg=np.zeros(k); dp=np.zeros(k); j=1
    if c['trend']!='none':
        u=EPS+SPAN*z[j]; db=u*da; db[j]+=a*SPAN; j+=1
    if c['period'] is not None:
        v=EPS+SPAN*z[j]; dg=-v*da; dg[j]+=(1-a)*SPAN; j+=1
    if c['trend']=='damped_add': dp[j]=.18
    level=c['initial']['level']; trend=c['initial'].get('trend',0.)
    dl=np.zeros(k); dt=np.zeros(k); seasons=np.array(c['initial'].get('seasonal',[]),dtype=float)
    ds=np.zeros((len(seasons),k)); sse=0.; grad=np.zeros(k)
    for t,y in enumerate(c['y']):
        base=level+phi*trend; dbase=dl+phi*dt+trend*dp
        phase=t%len(seasons) if len(seasons) else 0
        e=y-base-(seasons[phase] if len(seasons) else 0.)
        de=-dbase-(ds[phase] if len(seasons) else 0.)
        sse+=e*e; grad+=2*e*de
        level=base+a*e; dl=dbase+da*e+a*de
        if c['trend']!='none':
            dt=phi*dt+trend*dp+db*e+b*de; trend=phi*trend+b*e
        if len(seasons): ds[phase]+=dg*e+g*de; seasons[phase]+=g*e
    if not math.isfinite(sse) or sse<=0: raise ValueError('No finite positive innovation SSE')
    return .5*(math.log(2*math.pi)+1+math.log(sse/len(c['y']))),grad/(2*sse)

def qualification(z,c,converged):
    f,g=objective_gradient(z,c); distance=min(float(np.min(z)),float(np.min(1-z)))
    bound=distance<=1e-5; score=None if bound else float(np.max(np.abs(g)))
    return {'mean_negative_loglik':f,'unconstrained_z_gradient':None if bound else g,'score_infinity':score,
            'minimum_bound_distance_z':distance,'bound_limited':bound,'solver_converged':bool(converged),
            'finite_actual_objective':math.isfinite(f),'stationary':not bound and score<=1e-6,
            'stationarity_status':'not_evaluated_bound_limited' if bound else 'evaluated_interior',
            'checked_fitted_forecast':'allowed' if converged and not bound and score<=1e-6 else 'refused'}

def simulate(c,p,seed,n):
    rng=random.Random(seed); uniform=[]; noise=[]
    for _ in range((n+1)//2):
        u1=rng.random(); u2=rng.random(); uniform.extend([u1,u2]); r=math.sqrt(-2*math.log(u1))
        noise.extend([r*math.cos(2*math.pi*u2),r*math.sin(2*math.pi*u2)])
    noise=noise[:n]; level=c['initial']['level']; trend=c['initial'].get('trend',0.)
    seasons=c['initial'].get('seasonal',[]).copy(); y=[]
    for t,e in enumerate(noise):
        base=level+p.get('phi',1.)*trend; s=seasons[t%len(seasons)] if seasons else 0.; y.append(base+s+e)
        level=base+p['alpha']*e
        if c['trend']!='none': trend=p.get('phi',1.)*trend+p['beta']*e
        if seasons: seasons[t%len(seasons)]+=p['gamma']*e
    return y,{'seed':seed,'rng':'CPython random.Random MT19937','uniform_draws':uniform,'innovations':noise,
              'schedule':'Two random() uniforms per Box-Muller pair; cosine innovation first, sine second; no burn-in; sigma=1; retain first n innovations.'}

def fitting_cases():
    specs=[('simple','none',None,256,19071,{'alpha':.37}),
           ('trend','add',None,320,19072,{'alpha':.32,'beta':.16}),
           ('damped-seasonal','damped_add',7,392,19073,{'alpha':.28,'beta':.12,'gamma':.24,'phi':.92})]
    output=[]
    for name,trend,period,n,seed,true in specs:
        c={'id':name,'trend':trend,'period':period,'initial':{'level':12.5},'horizon':22}
        if trend!='none': c['initial']['trend']=1.25
        if period: c['initial']['seasonal']=[2.,-1.5,.75,3.,-.25,-2.,1.]
        c['y'],draws=simulate(c,true,seed,n); c['true_parameters']=true; c['random_schedule']=draws
        k=1+(trend!='none')+(period is not None)+(trend=='damped_add')
        starts=[np.full(k,.2),np.full(k,.5),np.full(k,.8)]
        attempts=[]
        for i,start in enumerate(starts+[starts[0]]):
            exhausted=i==3; opt={'maxiter':1 if exhausted else 1000,'maxfun':20000,'ftol':1e-14,'gtol':1e-10,'maxls':40}
            r=minimize(lambda z:objective_gradient(z,c),start,jac=True,bounds=[(0.,1.)]*k,method='L-BFGS-B',options=opt)
            q=qualification(r.x,c,r.success)
            attempts.append({'engine':'independent recurrence with analytic sensitivities','method':'L-BFGS-B','start_z':start,
                'options':opt,'raw':{'x_z':r.x,'fun':r.fun,'jac':r.jac,'success':r.success,'status':r.status,'message':str(r.message),'nit':r.nit,'nfev':r.nfev,'njev':r.njev},'qualification':q})
        # Different bounded solve confirms the local minimum using the same independently derived objective.
        r=minimize(lambda z:objective_gradient(z,c),starts[1],jac=True,bounds=[(0.,1.)]*k,method='SLSQP',options={'maxiter':1000,'ftol':1e-14})
        attempts.append({'engine':'independent recurrence with analytic sensitivities','method':'SLSQP','start_z':starts[1],
            'options':{'maxiter':1000,'ftol':1e-14},'raw':{'x_z':r.x,'fun':r.fun,'jac':r.jac,'success':r.success,'status':r.status,'message':str(r.message),'nit':r.nit,'nfev':r.nfev,'njev':r.njev},'qualification':qualification(r.x,c,r.success)})
        for attempt in attempts:
            probe=copy.deepcopy(c); probe['parameters']=physical(np.array(attempt['raw']['x_z']),c)
            attempt['actual_supplied_parameter_outputs']=recurrence(probe)
        qualified=[a for a in attempts if a['qualification']['checked_fitted_forecast']=='allowed']
        if not qualified: raise RuntimeError('No qualified independent fit: '+name)
        best=min(qualified,key=lambda a:a['qualification']['mean_negative_loglik']); z=np.array(best['raw']['x_z']); p=physical(z,c)
        step=1e-5; eye=np.eye(k)
        central=np.array([(objective_gradient(z+step*v,c)[0]-objective_gradient(z-step*v,c)[0])/(2*step) for v in eye])
        analytic=objective_gradient(z,c)[1]; ge=float(np.max(np.abs(central-analytic)))
        if ge>2e-7: raise AssertionError(('gradient_error', ge))
        hessian=np.column_stack([(objective_gradient(z+step*v,c)[1]-objective_gradient(z-step*v,c)[1])/(2*step) for v in eye]); eigen=np.linalg.eigvalsh((hessian+hessian.T)/2)
        if not (eigen[0]>.01 and eigen[-1]/eigen[0]<10000): raise AssertionError((name,eigen))
        cc=copy.deepcopy(c); cc['parameters']=p; expected=recurrence(cc)
        sm_attempts=[]; sm=model(c)
        for i,start in enumerate(starts+[starts[0]]):
            opts={'maxiter':1 if i==3 else 1000,'maxfun':20000,'pgtol':1e-10,'factr':10.,'epsilon':1e-8,'maxls':40}
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always')
                rr=sm.fit(start_params=pvector(physical(start,c)),disp=False,**opts)
            pp=dict(zip(p,rr.params)); zz=coordinates(pp,c); q=qualification(zz,c,rr.mle_retvals['converged'])
            raw={'parameters':pp,'z':zz,'mle_retvals':rr.mle_retvals,'loglik':rr.llf,'sse':rr.sse,'variance':rr.scale,
                 'fitted':rr.fittedvalues,'residuals':rr.resid,'states':rr.states,'forecast':rr.forecast(c['horizon']),
                 'warnings':[{'category':type(w.message).__name__,'message':str(w.message)} for w in ws]}
            sm_attempts.append({'start_z':start,'options':opts,'raw':raw,'qualification':q})
        sq=[x for x in sm_attempts if x['qualification']['checked_fitted_forecast']=='allowed']
        if not sq: raise RuntimeError('No qualified package fit: '+name)
        sb=min(sq,key=lambda x:x['qualification']['mean_negative_loglik']); raw=sb['raw']
        comparison={'maximum_coefficient_absolute_difference':max(abs(p[j]-raw['parameters'][j]) for j in p),
                    'mean_negative_loglik_absolute_difference':abs(expected['loglik']/n+sb['qualification']['mean_negative_loglik']),
                    'sse_relative_difference':abs(expected['sse']-raw['sse'])/expected['sse'],
                    'maximum_forecast_absolute_difference':maximum_difference(expected['forecast'],raw['forecast'])}
        if comparison['maximum_coefficient_absolute_difference']>.0002: raise AssertionError('maximum_coefficient_absolute_difference')
        if comparison['mean_negative_loglik_absolute_difference']>2e-8: raise AssertionError('mean_negative_loglik_absolute_difference')
        if comparison['sse_relative_difference']>5e-8: raise AssertionError('sse_relative_difference')
        if comparison['maximum_forecast_absolute_difference']>.002+2e-6*max(abs(v) for v in expected['forecast']): raise AssertionError('maximum_forecast_absolute_difference')
        c.update({'independent_attempts':attempts,'package_attempts':sm_attempts,'expected':{'z':z,'parameters':p,'outputs':expected},
                  'gradient_check':{'method':'central differences of mean NLL in z','step':step,'analytic':analytic,'central':central,'maximum_absolute_error':ge},
                  'local_identifiability':{'hessian_z':hessian,'symmetric_hessian_eigenvalues':eigen,'condition_number':float(eigen[-1]/eigen[0]),'claim':'Positive local curvature at this known-state interior stationary point. No global optimum claim.'},
                  'package_comparison':comparison})
        print(name,'score',best['qualification']['score_infinity'],'eigen',eigen,'package',comparison,flush=True)
        output.append(c)
    return output

def invalid_cases():
    base=copy.deepcopy(fixed_cases()[0]); out=[]
    specs=[('empty-data',{'y':[]},'empty observations'),('matrix-data',{'y':[[1,2],[3,4]]},'observations must be one dimensional'),
           ('nan-observation',{'y':[1,{'nonfinite':'nan'},3]},'finite observations required'),
           ('infinite-level',{'initial':{'level':{'nonfinite':'+infinity'}}},'finite known states required'),
           ('negative-alpha',{'parameters':{'alpha':-.1}},'alpha outside fixed domain'),
           ('alpha-over-one',{'parameters':{'alpha':1.1}},'alpha outside fixed domain'),
           ('irrelevant-beta',{'parameters':{'alpha':.3,'beta':.1}},'absent trend rejects beta'),
           ('irrelevant-period',{'period':4},'season declaration and initial states must agree'),
           ('negative-horizon',{'horizon':-1},'nonnegative integer horizon required')]
    for name,patch,reason in specs:
        c=copy.deepcopy(base); c.update(patch); c['id']=name; out.append({'id':name,'input':c,'expected_status':'reject','reason':reason})
    s=copy.deepcopy(fixed_cases()[7]); s.update({'period':4,'initial':{'level':2.,'seasonal':[1.,2.,3.]}})
    out.append({'id':'season-length','input':s,'expected_status':'reject','reason':'known seasonal state length differs from period'})
    for name,patch,reason in [
        ('beta-over-alpha',{'trend':'add','initial':{'level':2.,'trend':1.},'parameters':{'alpha':.3,'beta':.4}},'beta exceeds alpha'),
        ('gamma-over-complement',{'period':4,'initial':{'level':2.,'seasonal':[0.,1.,0.,-1.]},'parameters':{'alpha':.7,'gamma':.4}},'gamma exceeds one minus alpha'),
        ('zero-damping',{'trend':'damped_add','initial':{'level':2.,'trend':1.},'parameters':{'alpha':.3,'beta':.1,'phi':0.}},'damping must be positive'),
        ('damping-over-one',{'trend':'damped_add','initial':{'level':2.,'trend':1.},'parameters':{'alpha':.3,'beta':.1,'phi':1.01}},'damping exceeds one')]:
        c=copy.deepcopy(base); c.update(patch); c['id']=name; out.append({'id':name,'input':c,'expected_status':'reject','reason':reason})
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True); args=ap.parse_args(); dest=args.output.resolve()
    if dest==HERE: raise ValueError('Generate into a separate output directory')
    # Static audited provenance, notices and instructions are immutable generation inputs.
    copy_static_inputs(HERE,dest)
    provenance=json.loads((HERE/'provenance.json').read_text())
    for p in provenance['packages']:
        if md.version(p['name'])!=p['version']: raise AssertionError((p['name'], p['version']))
    if hashlib.sha256(Path(sys.executable).resolve().read_bytes()).hexdigest()!=provenance['runtime']['executable_sha256']:
        raise AssertionError('python executable hash mismatch')
    with threadpool_limits(limits=1):
        pools=threadpool_info()
        if not all(p['num_threads']==1 for p in pools): raise AssertionError('thread pool limit mismatch')
        dump(dest/'pool-runtime.json',[{k:p[k] for k in ['user_api','internal_api','num_threads','prefix','version','threading_layer','architecture'] if k in p} for p in pools])
        fixed=[]
        for c in fixed_cases():
            exact=recurrence(c,True); ef=exact_floats(exact); expected=recurrence(c)
            for field in ['fitted','residuals','states','forecast','sse','variance']:
                if not np.allclose(np.array(expected[field]),np.array(ef[field]),atol=1e-9,rtol=2e-11): raise AssertionError(c['id'])
            raw=package(c); qualification_fields={}
            for field in ['fitted','residuals','states','forecast','sse','variance','loglik']:
                if field=='loglik' and expected[field] is None:
                    qualification_fields[field]={'status':'not_defined_at_zero_sse','package_value_preserved':True}; continue
                try:
                    diff=maximum_difference(raw[field],expected[field]); ok=diff is not None and bool(np.allclose(raw[field],expected[field],atol=1e-9,rtol=2e-11))
                except (TypeError,KeyError,ValueError): diff=None; ok=False
                qualification_fields[field]={'status':'verified' if ok else 'package_defect_or_unavailable','maximum_absolute_difference':diff}
            fixed.append({'input':c,'exact_rational':exact,'expected':expected,'package_raw':raw,'package_output_qualification':qualification_fields})
        dump(dest/'fixed.json',fixed); dump(dest/'invalid.json',invalid_cases()); fits=fitting_cases(); dump(dest/'fits.json',fits)
        probes=[]
        for c in fits:
            z=np.array(c['expected']['z']); f,g=objective_gradient(z,c)
            checks=[]
            for op in ['scale','translate']:
                alt=copy.deepcopy(c); value=3.25 if op=='scale' else -7.5
                if op=='scale':
                    alt['y']=[v*value for v in alt['y']]
                    alt['initial']={key:[v*value for v in x] if isinstance(x,list) else x*value for key,x in alt['initial'].items()}
                else: alt['y']=[v+value for v in alt['y']]; alt['initial']['level']+=value
                ff,gg=objective_gradient(z,alt)
                if abs(ff-f-(math.log(value) if op=='scale' else 0.))>=1e-12: raise AssertionError('objective invariance mismatch')
                if np.max(np.abs(gg-g))>=1e-12: raise AssertionError('gradient invariance mismatch')
                checks.append({'operation':op,'constant':value,'mean_nll':ff,'gradient_z':gg})
            probes.append({'fit_id':c['id'],'kind':'coordinate_and_scaling_policy','transform_checks':checks,
                           'boundary_candidate':qualification(np.zeros(len(z)),c,True),
                           'nonstationary_candidate':qualification(np.full(len(z),.5),c,True)})
        c={'trend':'none','period':None,'initial':{'level':0.},'y':[1. if i%2==0 else -1. for i in range(256)],'horizon':3}
        rr=minimize(lambda z:objective_gradient(z,c),np.array([.5]),jac=True,bounds=[(0.,1.)],method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-14,'gtol':1e-10})
        if not (rr.success and rr.x[0]==0.): raise AssertionError('constrained boundary optimization mismatch')
        probes.append({'kind':'finite_constrained_boundary_optimum','input':c,'raw':{'z':rr.x,'objective':rr.fun,'gradient_z':rr.jac,'success':rr.success,'status':rr.status,'message':str(rr.message)},'qualification':qualification(rr.x,c,rr.success),'meaning':'Constrained optimum is finite; this fitted-forecast policy refuses boundary candidates.'})
        probes.append({'kind':'no_finite_candidate','input':{'trend':'none','period':None,'initial':{'level':0.},'y':[0.]*16,'horizon':3},'expected_fit_status':'error','reason':'Every smoothing candidate has zero SSE; no finite Gaussian variance maximum.'})
        dump(dest/'fit-outcomes.json',probes)
    files={str(f.relative_to(dest)):{'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size} for f in sorted(dest.rglob('*')) if f.is_file() and f.name!='manifest.json'}
    dump(dest/'manifest.json',{'schema':1,'reference':'statsmodels 0.15.0 ETSModel','data_origin':'Fresh synthetic inputs only','fixed_count':len(fixed),'invalid_count':len(invalid_cases()),'fit_count':3,'files':files,'self_hash_policy':'manifest.json is accounted for only by the external SHA-256 seal; no circular self-hash.'})
    print('manifest',hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest(),flush=True)

if __name__=='__main__': main()
