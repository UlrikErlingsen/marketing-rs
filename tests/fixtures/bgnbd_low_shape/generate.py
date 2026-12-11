"""Two independent mathematical evaluations. Reads input numbers only; imports no target implementation."""
import argparse,json,math
from pathlib import Path
import mpmath as mp
p=argparse.ArgumentParser();p.add_argument('--precision',type=int,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();assert not args.output.exists();mp.mp.dps=args.precision
cases=json.loads(Path(__file__).with_name('inputs.json').read_text());answers=[];worst=mp.mpf(0)
def exact(v):
 n,d=float(v).as_integer_ratio();return mp.mpf(n)/d
for case in cases:
 p,h=case['parameters'],case['history'];r,alpha,a,b=map(exact,[p['r'],p['alpha'],p['a'],p['b']]);x=h['x'];k=r+x;B=alpha+exact(h['t']);H=exact(case['horizon']);u=H/B;beta_b=b+x
 # s=-(b+x)*log(1-p) removes the beta density's difficult endpoint at p=1.
 def integrand(s):
  if not s:return mp.mpf(0)
  chance=-mp.expm1(-s/beta_b)
  kernel=-mp.expm1(-k*mp.log1p(chance*u))/chance
  return kernel*chance**(a-1)*mp.exp(-s)/(beta_b*mp.beta(a,beta_b))
 integral=mp.quad(integrand,[0,mp.mpf('.1'),1,10,100,mp.inf])
 z=H/(B+H);q=a-1;c=q+beta_b
 if q:
  analytic=c/q*(1-(1-z)**q*mp.hyp2f1(q+b-r,q,c,z))
 else:
  analytic=-beta_b*mp.diff(lambda offset:(1-z)**offset*mp.hyp2f1(offset+b-r,offset,offset+beta_b,z),0)
 difference=abs(integral-analytic)/abs(analytic);worst=max(worst,difference)
 assert difference<mp.mpf('1e-40'),(case['id'],difference)
 alive=mp.mpf(1) if not x else 1/(1+a/(b+x-1)*(B/(alpha+exact(h['tx'])))**k)
 answers.append({'id':case['id'],'probability_active':float(alive),'expected_if_active':float(integral),'expected_purchases':float(alive*integral),'analytic_expected_if_active':float(analytic)})
args.output.write_text(json.dumps(answers,indent=2,allow_nan=False)+'\n')
print(json.dumps({'precision':args.precision,'cases':len(answers),'max_relative_equation_difference':mp.nstr(worst,12)}))
