# SPDX-License-Identifier: MIT
"""Independent full-rank numeric logistic keys. No target invocation.

Use each binary predictor combination x1,x2. Set group odds to A*B^x1*C^x2
with positive integers A,B,C, and record exactly odds successes and one failure
per repeat. Then b=(ln A,ln B,ln C) solves the score equations exactly. Strict
positive group weights and full-rank design give the unique finite maximum.
Information is a rational sum of n*p*(1-p)*xx'. Invert it with exact Fraction
Gaussian elimination. Decimal logs/square roots give coefficient errors and
Wald statistics. For two LR degrees of freedom survival is exp(-LR/2).
The null MLE here is exact and differs from the finite simplex convention.
"""
from decimal import Decimal as D,localcontext
from fractions import Fraction as F
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'tests/fixtures/logistic-numeric';OUT.mkdir(exist_ok=True)
def inverse(a):
 n=len(a);m=[r+[F(i==j) for j in range(n)] for i,r in enumerate(a)]
 for i in range(n):
  pivot=m[i][i];assert pivot
  m[i]=[x/pivot for x in m[i]]
  for j in range(n):
   if j!=i:
    f=m[j][i];m[j]=[x-f*y for x,y in zip(m[j],m[i])]
 return [r[n:] for r in m]
def compute(prec):
 with localcontext() as ctx:
  ctx.prec=prec;cases=[]
  for a in [1,2,3]:
   for b in [1,2,3]:
    for c in [1,2,5]:
     groups=[];info=[[F(0) for _ in range(3)] for _ in range(3)];ll=D(0);total=successes=0
     for x in [0,1]:
      for y in [0,1]:
       odds=a*b**x*c**y;s=odds*3;n=(odds+1)*3;groups.append(dict(x=[1,x,y],successes=s,trials=n));row=[1,x,y];w=F(s*(n-s),n)
       for i in range(3):
        for j in range(3):info[i][j]+=w*row[i]*row[j]
       p=D(s)/n;ll+=D(s)*p.ln()+D(n-s)*(1-p).ln();total+=n;successes+=s
     cov=inverse(info);coef=[D(v).ln() for v in [a,b,c]];se=[(D(cov[i][i].numerator)/cov[i][i].denominator).sqrt() for i in range(3)];p=D(successes)/total;null=D(successes)*p.ln()+D(total-successes)*(1-p).ln()
     lr=D(0) if b==c==1 else 2*(ll-null)
     vals=dict(coefficients=coef,std_errors=se,wald=[(v/e)**2 for v,e in zip(coef,se)],log_likelihood=[ll],analytic_lr=[lr],analytic_lr_p=[(-lr/2).exp()])
     cases.append(dict(name=f'numeric_{a}_{b}_{c}',groups=groups,information=[[str(v) for v in r] for r in info],covariance=[[str(v) for v in r] for r in cov],expected={k:['0' if v==0 else format(v,'.95g') for v in vs] for k,vs in vals.items()}))
  return cases
if __name__=='__main__':
 low=compute(120);high=compute(180);assert low==high
 data=(json.dumps(dict(cases=high),sort_keys=True,indent=2)+'\n').encode();p=OUT/'keys.json'
 if p.exists():assert p.read_bytes()==data,'refusing changed answers'
 else:p.write_bytes(data)
 manifest={'generator':'tools/reference/generate_numeric.py','generator_license':'MIT','precisions':[120,180],'cases':len(high),'absolute_tolerance':1e-10,'analytic_lr_is_not_a_target_null_answer':True,'files':{'keys.json':hashlib.sha256(data).hexdigest(),'../../../tools/reference/generate_numeric.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
 data=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode();p=OUT/'manifest.json'
 if p.exists():assert p.read_bytes()==data,'refusing changed manifest'
 else:p.write_bytes(data)
 print('sealed independent numeric cases',len(high),'precision agreement 120/180 digits')
