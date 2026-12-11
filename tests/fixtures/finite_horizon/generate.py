# SPDX-License-Identifier: MIT
# Copyright 2026 Ulrik Øhrn Erlingsen
"""Original synthetic inputs and independent rational/Decimal answers. No native program is imported or called."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from pathlib import Path
import json,hashlib,sys,shutil

def dec(x):return D(x.numerator)/D(x.denominator)
def fixed(x):return str(x)
def dump(p,value):p.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
def compute_retention():
 inputs=[]
 for j in [0,1,3,7,13,21,29,31,32]:
  for n in [1,2,3,7,13,29,257,4294967295]:inputs.append((F(j,32),n))
 for base in [F(5,8),F(11,16),F(23,32)]:
  for n in [2,3,7,11]:
   a=base**n
   if F(float(a))==a:inputs.append((a,n))
 for annual in [float.fromhex('0x0.0000000000001p-1022'),float.fromhex('0x1.0000000000000p-1022'),2.**-199,1.-2.**-51]:
  for n in [1,2,7,257,4294967295]:inputs.append((F(annual),n))
 rows=[]
 for a,n in inputs:
  vals=[]
  for prec in [160,220]:
   with localcontext() as c:
    c.prec=prec
    value=D(0) if a==0 else D(1) if a==1 else (dec(a).ln()/D(n)).exp()
    vals.append(value)
  with localcontext() as c:
   c.prec=210
   assert abs(vals[0]-vals[1])<=max(abs(vals[1]),D('1e-500'))*D('1e-150')
   # A separate power operation checks the defining survival identity.
   if a not in [0,1]:assert abs(vals[1]**n-dec(a))<=dec(a)*D('1e-190')
  rows.append({'annual':float(a),'annual_exact':str(a),'periods_per_year':n,'expected_decimal':str(vals[1]),'precision_160_decimal':str(vals[0]),'identity':'period_retention**periods_per_year=annual'})
 return rows

def compute_finite():
 rows=[]
 inputs=[(F(j,32),F(k,16),n)for j in [0,3,7,13,21,29,32]for k in [-9,-3,0,3,7]for n in [0,1,7,19,63,129]]
 inputs += [(F(13,32),F(-19,32),n)for n in [0,1,19,513,4294967295]]
 inputs += [(F(13,32),F(-19,32)+F(1,2**52),4294967295)]
 for r,d,n in inputs:
  q=r/(1+d)
  if n<=1024:
   power=F(1);exact=F(0)
   for _ in range(n):power*=q;exact+=power
  elif q==1:exact=F(n)
  else:exact=None
  results=[]
  for prec in [160,220]:
   with localcontext() as c:
    c.prec=prec;qq=dec(q)
    if n<=1024:
     # Separate summation in reverse order, distinct from rational forward accumulation.
     value=sum((qq**t for t in range(n,0,-1)),D(0))
    elif q==1:value=D(n)
    else:value=qq*(1-qq**n)/(1-qq)
    results.append(value)
  with localcontext() as c:
   c.prec=210
   assert abs(results[0]-results[1])<=max(D(1),abs(results[1]))*D('1e-145')
   if exact is not None:assert abs(results[1]-dec(exact))<=max(D(1),abs(results[1]))*D('1e-195')
   tail=dec(q)**(n+1)/(1-dec(q)) if q<1 else None
   infinite=dec(q)/(1-dec(q)) if q<1 else None
   if tail is not None:assert abs(results[1]+tail-infinite)<=max(D(1),abs(infinite))*D('1e-195')
  rows.append({'retention':float(r),'discount':float(d),'periods':n,'retention_exact':str(r),'discount_exact':str(d),'q_exact':str(q),'expected_decimal':str(results[1]),'expected_exact':str(exact)if exact is not None else None,'precision_160_decimal':str(results[0]),'infinite_tail_after_N_decimal':str(tail)if tail is not None else None,'tail_formula':'q**(N+1)/(1-q)'if q<1 else 'No convergent infinite tail for q>=1','scope':'adversarial_large_N'if n>1024 and q!=1 else 'ordinary'})
 return rows

def main():
 kind=sys.argv[1];out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
 shutil.copyfile(__file__,out/'generate.py')
 shutil.copyfile(Path(__file__).with_name('LICENSE-MIT'),out/'LICENSE-MIT')
 rows=compute_retention()if kind=='retention'else compute_finite()
 dump(out/'expected.json',{'model':kind,'cases':rows})
 dump(out/'tolerances.json',{'frozen_before_native_comparison':True,'rule':'abs(actual-truth)<=absolute+relative*abs(truth)','absolute':0. if kind=='retention'else 2e-13,'relative':5e-13 if kind=='retention'else 3e-12})
 (out/'EQUATIONS.md').write_text('''# Original synthetic reference equations

Sunil Gupta and Donald R. Lehmann, 2003, "Customers as Assets", Journal of Interactive Marketing 17(1), 9-24, DOI 10.1002/dir.10045. The author-hosted article is at https://business.columbia.edu/sites/default/files-efs/pubfiles/721/gupta_customers.pdf. Its survival-weighted discounted sum motivates these independently derived identities. No article data, examples or prose are reproduced.

Constant survival across equally spaced opportunities gives survival r**t at period t. If annual survival is a over k equal periods, per-period survival p solves p**k=a. The positive real root is exp(log(a)/k), with exact endpoints zero and one. This is a declared constant-survival convention, not a new retention estimator.

For payments at ends of periods 1 through N, set q=r/(1+d). The dimensionless finite multiple is sum(q**t,t=1..N). Empty N gives zero and q=1 gives N. The omitted infinite tail is q**(N+1)/(1-q) only for 0<=q<1. Its addition to the finite sum gives q/(1-q). For q>=1, finite sums remain defined but there is no finite infinite-tail remainder. There is no payment at zero, margin growth or acquisition cost in this finite definition.

Inputs are original synthetic dyadic fractions. Their exact binary64 values are stored alongside the input numbers. Finite answers use exact Fraction polynomial accumulation and a separate reverse Decimal power sum. Large-N adversarial answers use 160/220-digit Decimal geometric identities; they are not qualified by a native result. Retention roots use 160/220-digit Decimal calculations and independently check the defining integer power. No compiled target, existing expected file, customer observation or supplied example is used.
''')
 (out/'README.md').write_text('# Original synthetic '+kind+' references\n\nGenerated with Python standard-library Fraction and Decimal. Values are immutable after generation. No dependency package, source paper or native target is bundled or executed. The generator is MIT licensed. Every payload file is hashed by manifest.json; SHA256SUMS hashes the manifest and payloads; `tests/closed_clv_precision.rs` pins the SHA-256 of `manifest.json`. Tolerances were fixed before native comparison. A disagreement requires investigation; it does not authorize rewriting an answer.\n')
 payload={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}for p in sorted(out.iterdir())}
 dump(out/'manifest.json',{'schema':1,'model':kind,'case_count':len(rows),'license':'MIT','data_origin':'original synthetic dyadic grid; no supplied examples or observations','precision_digits':[160,220],'files':payload})
 text=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n'for p in sorted(out.iterdir()));(out/'SHA256SUMS').write_text(text)
 print(json.dumps({'model':kind,'cases':len(rows),'manifest_sha256':hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),'SHA256SUMS_sha256':hashlib.sha256((out/'SHA256SUMS').read_bytes()).hexdigest()}))
if __name__=='__main__':main()
