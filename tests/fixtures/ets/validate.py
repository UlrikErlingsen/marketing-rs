"""Independent stdlib-only validator. Does not import the generator or statsmodels."""
import argparse
from decimal import Decimal as D, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


if not __debug__:
    raise RuntimeError('validation requires assertions enabled; optimized Python is not supported')


def load(p):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out: raise ValueError('Duplicate JSON key')
            out[k]=v
        return out
    return json.loads(p.read_text(),object_pairs_hook=pairs,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))


def close(a,b,atol=1e-9,rtol=2e-11):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: close(a[k],b[k],atol,rtol)
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for x,y in zip(a,b): close(x,y,atol,rtol)
    else:
        assert math.isfinite(float(a)) and math.isfinite(float(b))
        assert abs(float(a)-float(b))<=atol+rtol*abs(float(b)),(a,b)


def decimal_filter(c,p=None):
    # Chronological state vector: oldest season first. Consume and append it.
    conv=lambda x:D(str(x))
    par={k:conv(v) for k,v in (p or c['parameters']).items()}
    l=conv(c['initial']['level']); b=conv(c['initial'].get('trend',0))
    queue=[conv(v) for v in c['initial'].get('seasonal',[])]; original=queue.copy()
    a=par['alpha']; beta=par.get('beta',D(0)); g=par.get('gamma',D(0)); phi=par.get('phi',D(1))
    fitted=[]; errors=[]; states=[]; history=[]
    for i,y in enumerate(c['y']):
        old_l,old_b=l,b; old_s=queue.pop(0) if queue else D(0)
        yhat=old_l+phi*old_b+old_s; e=conv(y)-yhat
        l=old_l+phi*old_b+a*e
        b=phi*old_b+beta*e if c['trend']!='none' else D(0)
        row=[l]
        if c['trend']!='none': row.append(b)
        if c['period'] is not None:
            new_s=old_s+g*e; queue.append(new_s); original[i%len(original)]=new_s
            row.append(new_s); history.append(original.copy())
        fitted.append(yhat); errors.append(e); states.append(row)
    forecast=[]; fl=l; fb=b
    for h in range(c['horizon']):
        fb=phi*fb; fl=fl+fb
        forecast.append(fl+(queue[h%len(queue)] if queue else D(0)))
    sse=sum((v*v for v in errors),D(0)); n=D(len(errors)); var=sse/n
    ll=None if sse==0 else -n/2*((D(2)*D(str(math.pi))).ln()+1+var.ln())
    final={'level':l}
    if c['trend']!='none': final['trend']=b
    if queue: final.update({'seasonal_by_original_phase':original,'next_phase':len(errors)%len(queue),'seasonal_next_cycle':queue})
    return {'fitted':fitted,'residuals':errors,'states':states,'seasonal_history_by_original_phase':history,'forecast':forecast,
            'sse':sse,'variance':var,'loglik':ll,'final':final}


def verify_exact(decimal_value,rational_value):
    if isinstance(decimal_value,list):
        assert len(decimal_value)==len(rational_value)
        for a,b in zip(decimal_value,rational_value): verify_exact(a,b)
    elif isinstance(decimal_value,dict):
        assert decimal_value.keys()==rational_value.keys()
        for k in decimal_value: verify_exact(decimal_value[k],rational_value[k])
    elif isinstance(decimal_value,D):
        f=Fraction(rational_value); r=D(f.numerator)/D(f.denominator)
        assert abs(decimal_value-r)<D('1e-60')*max(D(1),abs(r))
    else: assert decimal_value==rational_value


def parameters(z,c):
    z=[D(str(x)) for x in z]; eps=D('.0001'); span=D('.9998'); a=eps+span*z[0]; j=1; out={'alpha':a}
    if c['trend']!='none': out['beta']=a*(eps+span*z[j]); j+=1
    if c['period'] is not None: out['gamma']=(1-a)*(eps+span*z[j]); j+=1
    if c['trend']=='damped_add': out['phi']=D('.8')+D('.18')*z[j]
    return out


def mean_nll(z,c):
    v=decimal_filter(c,parameters(z,c))['variance']
    if v<=0: raise ValueError('No finite positive variance')
    return ((D(2)*D(str(math.pi))).ln()+1+v.ln())/2


def gradient(z,c):
    h=D('1e-12'); out=[]
    for j in range(len(z)):
        plus=[D(str(v)) for v in z]; minus=plus.copy(); plus[j]+=h; minus[j]-=h
        out.append((mean_nll(plus,c)-mean_nll(minus,c))/(2*h))
    return out


def invalid(c):
    try:
        y=c['y']; p=c['parameters']; init=c['initial']; trend=c['trend']; m=c['period']
        if not y or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in y): return True
        for x in init.values():
            vals=x if isinstance(x,list) else [x]
            if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in vals): return True
        if not 0<=p['alpha']<=1: return True
        if trend=='none' and any(k in p for k in ['beta','phi']): return True
        if trend!='none' and not 0<=p['beta']<=p['alpha']: return True
        if trend=='damped_add' and not 0<p['phi']<=1: return True
        if m is not None:
            if not isinstance(m,int) or m<2 or len(init['seasonal'])!=m: return True
            if not 0<=p['gamma']<=1-p['alpha']: return True
        elif 'gamma' in p or 'seasonal' in init: return True
        if not isinstance(c['horizon'],int) or c['horizon']<0: return True
    except (KeyError,TypeError,ValueError): return True
    return False


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('directory',type=Path); ap.add_argument('--seal',type=Path); args=ap.parse_args(); root=args.directory
    manifest=load(root/'manifest.json')
    if args.seal:
        seal=load(args.seal)
        if hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()!=seal['manifest_sha256']:
            raise ValueError('Manifest seal mismatch')
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if actual!=set(manifest['files'])|{'manifest.json'}:
        raise ValueError('Unexpected or missing files')
    required={'generate.py','validate.py','sources.json','provenance.json','requirements.txt','METHODS.md','README.md','tolerances.json','THIRD_PARTY_NOTICES.md'}
    if not required<=actual:
        raise ValueError('Required fixture file missing')
    for name,r in manifest['files'].items():
        p=root/name
        if p.is_symlink(): raise ValueError(f'Symlink not allowed: {name}')
        if p.stat().st_size!=r['bytes']: raise ValueError(f'File size mismatch: {name}')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']: raise ValueError(f'File digest mismatch: {name}')
    for p in root.rglob('*.json'): load(p)
    fixed=load(root/'fixed.json'); by_id={c['input']['id']:c for c in fixed}; defects=0
    with localcontext() as ctx:
        ctx.prec=90
        for row in fixed:
            c=row['input']; assert not invalid(c); d=decimal_filter(c)
            for field in row['exact_rational']: verify_exact(d[field],row['exact_rational'][field])
            for field in ['fitted','residuals','states','forecast','sse','variance','seasonal_history_by_original_phase','final']:
                close(row['expected'][field],d[field])
            if d['loglik'] is None: assert row['expected']['loglik'] is None and row['expected']['likelihood_status']=='zero_sse_no_finite_gaussian_maximum'
            else: close(row['expected']['loglik'],d['loglik'])
            raw=row['package_raw']
            for field,q in row['package_output_qualification'].items():
                if q['status']=='verified': close(raw[field],row['expected'][field])
                elif q['status']=='package_defect_or_unavailable': defects+=1
                else: assert field=='loglik' and d['sse']==0
            if 'law' in c:
                law=c['law']; base=by_id[law['base_id']]['expected']; op=law['operation']; value=law['constant']; out=row['expected']
                for f in ['fitted','forecast']:
                    close(out[f],[v*value if op=='scale' else v+value for v in base[f]])
                close(out['residuals'],[v*value if op=='scale' else v for v in base['residuals']])
                close(out['sse'],base['sse']*value**2 if op=='scale' else base['sse'])
                close(out['loglik'],base['loglik']-len(c['y'])*math.log(value) if op=='scale' else base['loglik'])
        bad=load(root/'invalid.json'); assert all(invalid(x['input']) and x['expected_status']=='reject' for x in bad)
        fits=load(root/'fits.json')
        for c in fits:
            z=c['expected']['z']; g=gradient(z,c); close(g,c['gradient_check']['analytic'],1e-10,1e-8)
            assert max(abs(v) for v in g)<=D('1e-6')
            p=parameters(z,c)
            for k in p: close(p[k],c['expected']['parameters'][k],1e-13,1e-13)
            d=decimal_filter(c,p)
            for f in ['fitted','residuals','states','forecast','sse','variance','loglik','final']: close(c['expected']['outputs'][f],d[f])
            close(-d['loglik']/len(c['y']),mean_nll(z,c),1e-12,1e-12)
            for a in c['independent_attempts']+c['package_attempts']:
                q=a['qualification']; zz=a['raw'].get('x_z',a['raw'].get('z')); gg=gradient(zz,c)
                if q['bound_limited']:
                    assert q['unconstrained_z_gradient'] is None and q['score_infinity'] is None
                else: close(q['unconstrained_z_gradient'],gg,1e-9,1e-8)
                close(q['mean_negative_loglik'],mean_nll(zz,c),1e-12,1e-12)
                allowed=q['solver_converged'] and not q['bound_limited'] and max(abs(v) for v in gg)<=D('1e-6')
                assert (q['checked_fitted_forecast']=='allowed')==allowed
                da=decimal_filter(c,parameters(zz,c))
                if 'loglik' in a['raw']:
                    for field in ['loglik','sse','variance','fitted','residuals','states','forecast']: close(a['raw'][field],da[field])
                if 'actual_supplied_parameter_outputs' in a:
                    for field in ['loglik','sse','variance','fitted','residuals','states','forecast','final']: close(a['actual_supplied_parameter_outputs'][field],da[field])
            step=D('1e-5'); k=len(z); hh=[]
            for j in range(k):
                zp=[D(str(v)) for v in z]; zm=zp.copy(); zp[j]+=step; zm[j]-=step
                gp=gradient(zp,c); gm=gradient(zm,c)
                hh.append([(a-b)/(2*step) for a,b in zip(gp,gm)])
            hh=[[hh[j][i] for j in range(k)] for i in range(k)]
            close(c['local_identifiability']['hessian_z'],hh,2e-7,2e-7)
            chol=[[D(0)]*k for _ in range(k)]
            for i in range(k):
                for j in range(i+1):
                    value=(hh[i][j]+hh[j][i])/2-sum((chol[i][q]*chol[j][q] for q in range(j)),D(0))
                    if i==j: assert value>0; chol[i][j]=value.sqrt()
                    else: chol[i][j]=value/chol[j][j]
            assert any(x['qualification']['checked_fitted_forecast']=='refused' for x in c['independent_attempts'])
            assert any(x['qualification']['checked_fitted_forecast']=='allowed' for x in c['package_attempts'])
        probes=load(root/'fit-outcomes.json')
        boundary=next(p for p in probes if p['kind']=='finite_constrained_boundary_optimum')
        assert boundary['raw']['success'] and boundary['raw']['z']==[0.0]
        assert boundary['qualification']['checked_fitted_forecast']=='refused'
        zero=next(p for p in probes if p['kind']=='no_finite_candidate')
        for z in [[D('.1')],[D('.5')],[D('.9')]]:
            assert decimal_filter(zero['input'],parameters(z,zero['input']))['sse']==0
    if not (len(fixed)==manifest['fixed_count'] and len(bad)==manifest['invalid_count'] and len(fits)==3):
        raise ValueError('Fixture count mismatch')
    print(json.dumps({'status':'passed','fixed_cases':len(fixed),'invalid_cases':len(bad),'fits':len(fits),'flagged_package_output_fields':defects},sort_keys=True))

if __name__=='__main__': main()
