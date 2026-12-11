"""Original synthetic beta-mixture evidence.

Usage: python3 -B tests/fixtures/sbg_duration/generate_independent.py

Writes cases.json and baselines.json beside this file. When they exist it compares the bytes it would write and
exits 1 on a difference; it never overwrites a generated answer.
"""
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
import pathlib,json,hashlib,math
DEST=pathlib.Path(__file__).resolve().parent
def binary(s):return F.from_float(float(s))
def ratio(x,rounding):
 with localcontext() as c:
  c.prec=100;c.rounding=rounding;return Decimal(x.numerator)/Decimal(x.denominator)
def op(a,b,kind,rounding):
 with localcontext() as c:
  c.prec=100;c.rounding=rounding
  return a+b if kind=='+' else a*b

def exact(x):return str(ratio(x,ROUND_FLOOR))
def interval(x):return [str(ratio(x,ROUND_FLOOR)),str(ratio(x,ROUND_CEILING))]
def series(a,b,d,n):
 z=F(1)/(1+d);post=b if n is None else b+n-1
 ml=mu=Decimal(1);zl=zu=Decimal(1);lo=hi=Decimal(0)
 lower_z=ratio(z,ROUND_FLOOR);upper_z=ratio(z,ROUND_CEILING)
 tail_scale=ratio(z/(1-z),ROUND_CEILING)
 for k in range(3000):
  if n is not None or k>0:
   j=k if n is not None else k-1
   q=(post+j)/(a+post+j)
   ml=op(ml,ratio(q,ROUND_FLOOR),'*',ROUND_FLOOR);mu=op(mu,ratio(q,ROUND_CEILING),'*',ROUND_CEILING)
  lo=op(lo,op(ml,zl,'*',ROUND_FLOOR),'+',ROUND_FLOOR)
  hi=op(hi,op(mu,zu,'*',ROUND_CEILING),'+',ROUND_CEILING)
  tail=op(op(mu,zu,'*',ROUND_CEILING),tail_scale,'*',ROUND_CEILING)
  upper=op(hi,tail,'+',ROUND_CEILING)
  if tail < max(lo,Decimal('1e-200'))*Decimal('1e-78'):
   return {'lower':str(lo),'upper':str(upper),'truncation_tail_upper':str(tail),'terms':k+1,'arithmetic':'100-digit directed Decimal enclosure of exact binary-input beta moments'}
  zl=op(zl,lower_z,'*',ROUND_FLOOR);zu=op(zu,upper_z,'*',ROUND_CEILING)
 raise RuntimeError('oracle tail work exceeded; no answer generated')
parameters=[('0.2','0.5'),('0.5','2'),('1','1'),('1.5','3.5'),('2','7'),('5','0.25'),('11','19'),('0.03125','31'),('2','1e-20'),('1e-20','1e-20')]
cases=[]
for i,(sa,sb) in enumerate(parameters):
 a,b=binary(sa),binary(sb);p=[sa,sb]
 cases.append({'id':f'mean-{i}','operation':'mean_churn','parameters':p,'expected_interval':interval(a/(a+b))})
 for t in [1,2,3,17,89]:
  moment=F(1)
  for j in range(t-1):moment*=(b+j)/(a+b+j)
  answer=moment*a/(a+b+t-1)
  cases.append({'id':f'duration-{i}-{t}','operation':'duration_probability','parameters':p,'period':t,'expected_interval':interval(answer)})
 for sd in ['0.25','1','3']:
  d=binary(sd)
  for n in [None,1,4,29]:cases.append({'id':f'discounted-{i}-{sd}-{n}','operation':'discounted_series','parameters':p,'discount':sd,'renewal':n,'expected_interval':list(series(a,b,d,n)[k] for k in ['lower','upper']),'oracle':series(a,b,d,n)})
 if a>1:
  for n in [None,1,4,29]:
   answer=(a+b-1)/(a-1) if n is None else (b+n-1)/(a-1)
   cases.append({'id':f'undiscounted-{i}-{n}','operation':'discounted_series','parameters':p,'discount':'0','renewal':n,'expected_interval':interval(answer)})
# four_counts, five_counts and three_counts of tools/reference/sbg_edge_cohorts/generate.py, then two shapes:
# 29 customers who all stay, and 31 who all churn in period 1.
cohorts=[[40,31,27,23],[55,43,33,28,22],[20,12,7],[29,29,29],[31,0,0]]
baseline=[]
for i,s in enumerate(cohorts):
 churn=F(s[0]-s[-1]);exposure=F(sum(s[:-1]));entry={'id':f'baseline-{i}','survivors':s}
 if churn==0 or churn>=exposure:entry['expected']=None
 else:
  p=F.from_float(float(churn/exposure))
  with localcontext() as c:
   c.prec=100;dp=Decimal(p.numerator)/Decimal(p.denominator)
   ll=Decimal(churn.numerator)*dp.ln()+Decimal((exposure-churn).numerator)*(1-dp).ln()
  entry['expected']={'probability_interval':interval(churn/exposure),'log_likelihood':str(ll),'derivation':'departures*ln(p)+(exposure-departures)*ln(1-p), with p rounded to binary64 after exact integer MLE'}
 baseline.append(entry)
payloads={'cases.json':cases,'baselines.json':baseline}
texts={name:json.dumps(value,indent=2)+'\n' for name,value in payloads.items()}
existing=[name for name in texts if (DEST/name).exists()]
if existing:
 different=[name for name in existing if (DEST/name).read_text()!=texts[name]]
 print('identical' if not different else 'different: '+', '.join(different))
 if different:raise SystemExit(1)
else:
 for name,text in texts.items():(DEST/name).write_text(text)
print(len(cases),'independent scalar cases;',len(baseline),'baseline cases')
