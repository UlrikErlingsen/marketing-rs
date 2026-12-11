"""Input-only untransformed equation-10 oracle. Never reads native outputs."""
from pathlib import Path
import argparse,json
import mpmath as mp
p=argparse.ArgumentParser();p.add_argument('--precision',type=int,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();assert not args.output.exists();mp.mp.dps=args.precision
root=Path(__file__).resolve().parent
inputs=json.loads((root/'inputs.json').read_text())
def exact(v):
 n,d=float(v).as_integer_ratio();return mp.mpf(n)/d
out=[];worst=mp.mpf(0)
for case in inputs:
 p=case['parameters'];h=case['history'];r,alpha,a,b=map(exact,[p['r'],p['alpha'],p['a'],p['b']]);x=h['x'];u=exact(case['horizon'])/(alpha+exact(h['t']));q=a-1;c=q+b+x;z=u/(1+u);k=r+x
 if q:
  direct=c/q*(1-(1+u)**(-k)*mp.hyp2f1(k,b+x,c,z))
  transformed=c/q*(1-(1+u)**(-q)*mp.hyp2f1(q+b-r,q,c,z))
 else:
  direct=-(b+x)*mp.diff(lambda v:(1+u)**(-k)*mp.hyp2f1(k,b+x,b+x+v,z),0)
  transformed=-(b+x)*mp.diff(lambda v:(1+u)**(-v)*mp.hyp2f1(v+b-r,v,v+b+x,z),0)
 disagreement=abs((direct-transformed)/direct);worst=max(worst,disagreement);assert disagreement<mp.mpf('1e-60')
 out.append(dict(id=case['id'],probability_active=1.,expected_if_active=float(direct),expected_purchases=float(direct)))
args.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(cases=len(out),precision=args.precision,max_formulation_disagreement=mp.nstr(worst,14))))
