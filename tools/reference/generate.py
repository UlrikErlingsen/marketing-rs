# SPDX-License-Identifier: MIT
"""Independent Decimal answer keys. Never invokes a target implementation.

For a saturated intercept-plus-dummy design each group has p=s/n exactly.
The MLE group logit is ln(s/(n-s)); intercept is the baseline logit and
other coefficients subtract it. In the group-logit basis the inverse
information is diagonal n/(s*(n-s)). Transforming that covariance gives
var(intercept)=v0, var(dummy_j)=v0+vj. Bernoulli likelihood is the exact
count-weighted log of group probabilities. Wald survival is erfc(sqrt(W/2)).
The erfc computation uses the alternating erf Taylor expansion. Its
absolute remainder is bounded by the first omitted term after terms
become decreasing; stop below 10^(-precision+15). Keys are independently
recomputed at 120 and 180 digits before sealing. Only synthetic counts.
"""
from decimal import Decimal as D,localcontext
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'tests/fixtures/logistic'

def pi():
    # Machin's identity, with alternating arctangent-series error bounds.
    def atan(q):
        x=D(1)/q; total=x; term=x; j=1
        while True:
            term *= -x*x; delta=term/(2*j+1);total+=delta;j+=1
            if abs(delta)<D(10)**(-__import__('decimal').getcontext().prec+8):return total
    return 16*atan(D(5))-4*atan(D(239))
def erfc(x):
    term=x;total=x;k=0
    while True:
        k+=1;term *= -x*x/k;delta=term/(2*k+1);total+=delta
        if k>int(x*x)+2 and abs(delta)<D(10)**(-__import__('decimal').getcontext().prec+15):break
    return 1-2*total/pi().sqrt()
def compute(prec):
    with localcontext() as c:
        c.prec=prec
        cases=[]
        for groups in range(1,6):
            for seed in range(12):
                counts=[]
                for j in range(groups):
                    n=13+(seed*7+j*11)%29;s=2+(seed*3+j*7)%(n-3);counts.append([s,n])
                logits=[(D(s)/D(n-s)).ln() for s,n in counts]
                b=[logits[0]]+[x-logits[0] for x in logits[1:]]
                v=[D(n)/(D(s)*D(n-s)) for s,n in counts]
                se=[v[0].sqrt()]+[(v[0]+x).sqrt() for x in v[1:]]
                w=[(x/y)**2 for x,y in zip(b,se)]
                probs=[D(s)/D(n) for s,n in counts]
                ll=sum(D(s)*p.ln()+D(n-s)*(1-p).ln() for (s,n),p in zip(counts,probs))
                total=sum(n for s,n in counts);successes=sum(s for s,n in counts);base=D(successes)/total
                null=D(successes)*base.ln()+D(total-successes)*(1-base).ln()
                cases.append(dict(name=f'groups_{groups}_seed_{seed}',counts=counts,expected={k:[format(x,'.95g') for x in vals] for k,vals in {'coefficients':b,'std_errors':se,'wald':w,'p_values':[erfc((x/2).sqrt()) for x in w],'odds_ratios':[x.exp() for x in b],'probabilities':probs}.items()}|{'log_likelihood':format(ll,'.95g'),'analytic_null_likelihood':format(null,'.95g')}))
        return cases

def main():
    low=compute(120);high=compute(180)
    assert low==high,'precision cross-check failed'
    data=(json.dumps({'cases':high},sort_keys=True,indent=2)+'\n').encode()
    target=OUT/'keys.json'
    if target.exists():assert target.read_bytes()==data,'sealed keys differ; refusing overwrite'
    else:target.write_bytes(data)
    manifest={'schema':1,'generator':'tools/reference/generate.py','generator_license':'MIT','precisions':[120,180],'cases':len(high),'parameter_convention':'intercept plus observed-group dummies, first sorted group baseline','null_convention':'analytic null key is a mathematical diagnostic, not an expected answer for the finite simplex implementation','tolerance':{'coefficient_uncertainty_probability_and_log_likelihood_absolute':1e-10},'files':{'keys.json':hashlib.sha256(data).hexdigest(),'../../../tools/reference/generate.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    encoded=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode();mp=OUT/'manifest.json'
    if mp.exists():assert mp.read_bytes()==encoded,'sealed manifest differs; refusing overwrite'
    else:mp.write_bytes(encoded)
    print('sealed independent cases',len(high),'precision agreement 120/180 digits')
if __name__=='__main__':main()
