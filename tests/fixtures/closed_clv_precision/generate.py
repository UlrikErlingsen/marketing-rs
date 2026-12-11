"""Independent synthetic closed-form keys. No native module is imported or called.

usage: python3 generate.py OUTPUT_DIR
Writes the bundle into OUTPUT_DIR, which must not exist, and its external seal beside it as
closed_clv_precision.seal.json. The licence file is copied from this script's folder."""
from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction
import json,hashlib,random,shutil,sys
HERE=Path(__file__).resolve().parent
if len(sys.argv)!=2:raise SystemExit('usage: generate.py OUTPUT_DIR')
OUT=Path(sys.argv[1]).resolve()
SEAL=OUT.parent/'closed_clv_precision.seal.json'
def dec(x):
 f=Fraction.from_float(x);return Decimal(f.numerator)/Decimal(f.denominator)
def sum_power(q,n):
 # Concatenate disjoint polynomial blocks; no logarithm or closed quotient.
 power,total=Decimal(1),Decimal(0)
 block,blocksum=q,Decimal(1)
 while n:
  if n&1:total+=power*blocksum;power*=block
  blocksum+=block*blocksum;block*=block;n//=2
 return power,total
def finite(r,d,first,terms):
 q=dec(r)/(1+dec(d));p,s=sum_power(q,terms);start,_=sum_power(q,first)
 return start*s
rng=random.Random(11012026);sums=[];rates=[]
for i in range(140):
 r=rng.randrange(1,1025)/1024;d=rng.randrange(-8,1025)/1024;n=rng.randrange(1,1500);first=rng.randrange(0,120)
 sums.append([r,d,first,n,'ordinary'])
for r in [13/32,1/2,3/4,1.0]:
 for offset in [-2**-52,-2**-54,0.,2**-54,2**-52,2**-30,2**-66]:
  d=r-1+offset
  if d<=-1:continue
  for first,n in [(1,2**32-1),(0,2**32),(2**32-100,100)]:sums.append([r,d,first,n,'near_unit_large_horizon'])
for r,d,first,n in [(0.,.1,0,5),(0.,.1,1,5),(1.,0.,0,2**32),(1.,0.,1,0),(1e-300,0.,1,1),(1e-300,0.,2,1),(2**-52,-1+2**-53,1,1000),(1.,1e300,1,1),(1.,1e300,2,1)]:sums.append([r,d,first,n,'range_endpoint'])
for a in [0.,2**-66,-2**-66,2**-52,-2**-52,1e-300,-1e-300,5e-324,-5e-324,-1+2**-53,1e300,.125,-.75]:
 for k in [1,2,13,12,2**32-1]:rates.append([a,k,'boundary'])
for i in range(120):rates.append([rng.randrange(-1023,8193)/1024,rng.randrange(1,1000),'ordinary'])
def answers(prec):
 with localcontext() as ctx:
  ctx.prec=prec;ctx.Emax=999999999;ctx.Emin=-999999999
  fs=[];rs=[]
  for r,d,first,n,scope in sums:
   value=finite(r,d,first,n)
   fs.append({'retention':r,'discount':d,'first':first,'terms':n,'scope':scope,'expected_decimal':str(value)})
  for a,k,scope in rates:
   # Defining effective-compounding root; high precision avoids subtractive loss.
   root=(1+dec(a))**(Decimal(1)/k);value=root-1
   # Check defining annual accumulation independently using integer powering.
   reconstructed,_=sum_power(root,k)
   assert abs(reconstructed-(1+dec(a)))<=Decimal(10)**(-prec+15)*max(Decimal(1),abs(dec(a)))
   rs.append({'annual':a,'periods':k,'scope':scope,'effective_decimal':str(value),'nominal_decimal':str(dec(a)/k)})
  return fs,rs
if OUT.exists() or SEAL.exists():raise SystemExit('Refuse overwriting sealed bundle')
a,b=answers(700);c,d=answers(800)
for l,r in [(a,c),(b,d)]:
 for x,y in zip(l,r):
  for key in ['expected_decimal','effective_decimal','nominal_decimal']:
   if key in x:
    with localcontext() as ctx:
     ctx.prec=850;u,v=Decimal(x[key]),Decimal(y[key]);assert abs(u-v)<=Decimal('1e-300')*max(abs(v),Decimal('1e-1000'))
OUT.mkdir(parents=True)
(OUT/'expected.json').write_text(json.dumps({'sum_cases':a,'discount_cases':b},indent=2)+'\n')
(OUT/'tolerances.json').write_text(json.dumps({'relative':3e-12,'absolute':0,'admission':'Positive or negative nonzero subnormal results, positive overflow and unresolved conditioning may refuse. Exact zero endpoints stay exact.'},indent=2)+'\n')
(OUT/'generate.py').write_bytes(Path(__file__).read_bytes())
shutil.copyfile(HERE/'LICENSE-MIT',OUT/'LICENSE-MIT')
(OUT/'README.md').write_text('Synthetic binary64 inputs and independent Decimal polynomial-block sums or defining compounding roots. No published numeric data or target outputs are used. MIT licensed by the accompanying notice.\n')
(OUT/'EQUATIONS.md').write_text('For q=r/(1+d), the sum contains terms q^first through q^(first+terms-1). Block concatenation uses S_(a+b)=S_a+q^a*S_b. Effective periodic discount solves (1+x)^k=1+a, while nominal discount is a/k. There is no period-zero payment unless first is zero. Decimal evaluations at 700 and 800 digits independently agree to 300 relative digits. Rounding to f64 and admission are tested separately.\n')
manifest={'licence':"The data in this folder were generated for this crate and are under MIT OR Apache-2.0; a third-party licence file here keeps its own terms.",'method':'Independent Decimal 700/800-digit defining root and polynomial block construction','sum_cases':len(a),'discount_cases':len(b),'files':{}}
for p in sorted(OUT.iterdir()):manifest['files'][p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
seal={'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir())}}
SEAL.write_text(json.dumps(seal,indent=2)+'\n')
print(len(a),len(b),hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest())
