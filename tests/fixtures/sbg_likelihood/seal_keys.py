#!/usr/bin/env python3
"""Independent exact beta-ratio products; no native output is read."""
from fractions import Fraction as F
from decimal import Decimal as D, localcontext
from pathlib import Path
import hashlib,json,random
ROOT=Path(__file__).resolve().parent

def sequence(spec):
    if isinstance(spec,list): return spec
    if spec['kind']=='constant': return [spec['count']]*(spec['periods']+1)
    return [max(0,spec['count']-spec['drop']*i) for i in range(spec['periods']+1)]

def reference(c,precision):
    a,b=map(lambda x:F(float(x)),c['parameters']); s=sequence(c['survivors'])
    # P(T=t)=B(a+1,b+t-1)/B(a,b); S(T)=B(a,b+T)/B(a,b).
    # Integer rising-factorial ratios are exact before their logs are taken.
    def ln(q): return (D(q.numerator)/D(q.denominator)).ln()
    with localcontext() as ctx:
        ctx.prec=precision
        surv=F(1); total=D(0)
        for t in range(1,len(s)):
            mass=surv*a/(a+b+t-1)
            if s[t-1]!=s[t]: total+=D(s[t-1]-s[t])*ln(mass)
            surv*= (b+t-1)/(a+b+t-1)
        if s[-1]: total+=D(s[-1])*ln(surv)
        return total

def case(i,a,b,s,outcome='value',group='synthetic'):
    return dict(id=i,parameters=[str(a),str(b)],survivors=s,outcome=outcome,group=group)
# Cohort origins. Series come from tools/reference/sbg_edge_cohorts/generate.py: four_counts [40,31,27,23],
# censored_six [100,85,75,64,53,48], weighted_four [40,26,22,15] (multiplied by k) and small_three [41,28,15].
# no-risk-zero-tail is small_three's first two counts followed by four zeros. Every other fixed cohort is a shape
# defined by a rule: n customers who all stay ([n,n,n]), all churn in period 1 ([n,0,0] and [113,0,0,0]), the
# largest u64 counts minus 0, 1, 2, three consecutive integers around 2^53, or a constant or linear sequence over
# 10,000 periods; the counts 29, 37, 113 and 12037 are arbitrary sizes. The original-synthetic cases are drawn
# from random.Random(17112026) below.
if __name__ == '__main__':
    C=[case('tiny-alpha-all-stay','7e-16',1,[37,37,37]),
    case('very-tiny-alpha-all-stay','1e-20',1,[29,29,29]),
    case('near-one-all-churn',1,'7e-16',[37,0,0]),
    case('near-one-very-tiny-all-churn',1,'1e-20',[37,0,0]),
    case('tiny-both','1e-20','1e-20',[41,28,15]),
    # (.7, 1.2) here and in weighted-count below was chosen near the Regular segment's estimates (0.704, 1.182),
    # first reported in Fader and Hardie (2007), Journal of Interactive Marketing 21(1), 76-90 (p. 9 of the May 2006
    # working paper, page 11 of the PDF file), and restated in
    # Fader, Hardie, Liu, Davin and Steenburgh (2018), Journal of Interactive Marketing 43, 1-16, Table 2, p. 3.
    case('normal',2,3,[40,31,27,23]),case('normal-censored',.7,1.2,[100,85,75,64,53,48]),
    case('all-censored',2,3,[37,37,37]),case('all-churn',2,3,[37,0,0]),
    case('no-risk-zero-tail',2,3,[41,28,0,0,0,0]),
    case('underflow-probability-log-available','1e300','1e-300',[40,31,27,23]),
    case('overflow-shape-sum','1e308','1e308',[41,28,15]),
    case('min-normal-shapes','2.2250738585072014e-308','2.2250738585072014e-308',[41,28,15]),
    case('min-subnormal-both','5e-324','5e-324',[41,28,15],'refuse'),
    case('min-subnormal-retention-loss','5e-324',1,[37,37,37],'refuse'),
    case('underflow-retention-loss','5e-324','1e308',[37,37,37],'refuse'),
    case('underflow-churn-loss','1e308','5e-324',[37,0,0],'refuse'),
    case('unresolved-subnormal-loss','1e-320',1,[37,37,37],'refuse'),
    case('resolved-subnormal-loss','1e-309',1,[37,37,37]),
    case('maximum-count',2,3,[2**64-1,2**64-2,2**64-3]),
    case('above-f64-integer-precision',.3,2,[2**53+1,2**53,2**53-1]),
    case('max-period-censored',2,3,dict(kind='constant',count=37,periods=10000)),
    case('max-period-deaths',2,3,dict(kind='linear',count=12037,drop=1,periods=10000)),
    case('period-cap',2,3,dict(kind='constant',count=37,periods=10001),'refuse')]
    for power in [-300,-100,-20,-16,-15,-14,-8,-2,0,2,8,100,300]:
        for reverse in [False,True]:
            a,b=(10.**power,1.) if not reverse else (1.,10.**power)
            s=[113,113,113,113] if not reverse else [113,0,0,0]
            outcome='value'
            C.append(case(f'precision-sweep-{power}-{int(reverse)}',a,b,s,outcome,'precision_sweep'))
    # Weighted counts are the API's aggregate u64 multiplicities, not extra f64 weights.
    for k in [1,17,1000000]: C.append(case(f'weighted-count-{k}',.7,1.2,[n*k for n in [40,26,22,15]],group='weighted_counts'))
    rng=random.Random(17112026)
    for i in range(24):
        a,b=10**rng.uniform(-4,4),10**rng.uniform(-4,4); s=[rng.randrange(50,10000)]
        for t in range(rng.randrange(2,31)): s.append(rng.randrange(s[-1]+1))
        C.append(case(f'original-synthetic-{i}',a,b,s))
    for c in C:
        precisions=(850,1000) if min(map(lambda x:float(x),c['parameters']))<1e-50 or max(map(lambda x:float(x),c['parameters']))>1e50 else (200,320)
        lo=reference(c,precisions[0]); hi=reference(c,precisions[1])
        if hi!=0 and abs((lo-hi)/hi)>D('1e-160'): raise AssertionError(c['id'])
        c['expected_log_likelihood']=format(hi,'.170g')
    # No generated fixture is ever overwritten; replay writes distinct files.
    raw=(json.dumps(dict(schema=1,relative_tolerance='2e-12',absolute_tolerance='0',cases=C),indent=2)+'\n').encode()
    p=ROOT/'fresh-keys.json'
    if p.exists():
        if p.read_bytes()!=raw: raise AssertionError('fresh-keys.json differs')
    else:
        p.write_bytes(raw); p.chmod(0o444)
    seal=dict(algorithm='SHA-256',file=p.name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),cases=len(C),precision_digits=[[200,320],[850,1000]],agreement_digits=160,inputs='Exact binary64 values parsed from decimal input strings; exact integer counts',oracle='Exact rational beta rising-factorial ratios followed by Python Decimal logarithms; independent of native likelihood implementation',sealed_before_native_execution=True)
    q=ROOT/'fresh-keys.seal.json'
    if q.exists():
        if json.loads(q.read_text())!=seal: raise AssertionError('fresh-keys.seal.json differs')
    else: q.write_text(json.dumps(seal,indent=2)+'\n');q.chmod(0o444)
    print(json.dumps(seal,indent=2))
