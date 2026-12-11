#!/usr/bin/env python3
"""Original synthetic binary64 keys. No native float arithmetic or model imports."""
from fractions import Fraction as F
from decimal import Decimal as D, localcontext
from pathlib import Path
import hashlib, json, random, sys
SIGN=1<<63; INF=0x7ff0000000000000; MIN=1<<52

def rational(bits):
    e=(bits>>52)&2047; m=bits&((1<<52)-1)
    assert e != 2047
    x=F(m if e==0 else m+(1<<52))*F(2)**(-1074 if e==0 else e-1075)
    return -x if bits&SIGN else x

def rounded(x, negative_zero=False):
    sign=SIGN if x<0 or (not x and negative_zero) else 0; x=abs(x)
    if not x: return sign
    e=x.numerator.bit_length()-x.denominator.bit_length()
    if x<F(2)**e: e-=1
    k=max(e-52,-1074)
    scaled=x/F(2)**k; n,r=divmod(scaled.numerator,scaled.denominator)
    n+=2*r>scaled.denominator or (2*r==scaled.denominator and n%2==1)
    if n==0:return sign
    if k==-1074 and n<1<<52:return sign|n
    if n==1<<53:n>>=1;k+=1
    exponent=k+1075
    if exponent>=2047:return sign|INF
    return sign|(exponent<<52)|(n-(1<<52))

def finite(b):return b is not None and b&INF != INF

def special(b):
    if b is None:return 'missing'
    if b&INF==INF:return 'nan' if b&((1<<52)-1) else 'inf'
    return 'finite'

def mul(a,b):
    s=(a^b)&SIGN
    if special(a)=='nan' or special(b)=='nan':return INF|1
    if special(a)=='inf' or special(b)=='inf':
        other=b if special(a)=='inf' else a
        return INF|1 if finite(other) and rational(other)==0 else s|INF
    return rounded(rational(a)*rational(b),bool(s))

def outcome(a,b,s):
    if a is None or b is None or special(a)=='nan' or special(b)=='nan':return 'none',None
    if (b&SIGN) or (finite(b) and rational(b)<=0):return 'none',None
    if special(a)=='inf' and special(b)=='inf':q=INF|1
    elif special(a)=='inf':q=a
    elif special(b)=='inf':q=a&SIGN
    else:q=rounded(rational(a)/rational(b),bool((a^b)&SIGN))
    return 'some',mul(q,s)

def admitted(a,b,s):
    if not all(map(finite,(a,b,s))):return 'input'
    if rational(b)<=0:return 'denominator'
    q=rounded(rational(a)/rational(b),bool((a^b)&SIGN))
    if not finite(q):return 'quotient_overflow'
    if rational(a) and q&~SIGN==0:return 'quotient_underflow'
    if 0<q&~SIGN<MIN:return 'quotient_subnormal'
    z=mul(q,s)
    if not finite(z):return 'result_overflow'
    if rational(q) and rational(s) and z&~SIGN==0:return 'result_underflow'
    if 0<z&~SIGN<MIN:return 'result_subnormal'
    return 'ok'

def dec(x,p):
    with localcontext() as c:c.prec=p;return D(x.numerator)/D(x.denominator)

def hexed(b):return '-' if b is None else f'{b:016x}'

def cases():
    one=rounded(F(1)); thousand=rounded(F(1000)); maxf=INF-1
    vals=[0,SIGN,1,2,MIN-1,MIN,MIN+1,rounded(F(1,10)),one,rounded(F(2)),rounded(F(3)),thousand,maxf,INF,SIGN|INF,INF|1,None]
    for i,a in enumerate(vals):
        for j,b in enumerate(vals):
            for s in (one,thousand,0,SIGN,rounded(F(-1)),1,INF,INF|1):yield f'grid_{i}_{j}_{hexed(s)}','safe_ratio',a,b,s
    for name in ('cpm','cpc','cost_per_redemption','roas'):
        s=thousand if name=='cpm' else one
        for a,b in [(F(120),F(30000)),(F(10),F(3)),(F(-120),F(30000)),(F(0),F(5)),(F(72,5),F(8)),(F(1,3),F(7,11))]:
            yield f'ordinary_{name}_{a}_{b}',name,rounded(a),rounded(b),s
    r=random.Random(740429)
    for i in range(5000):
        a=r.getrandbits(64); b=r.getrandbits(63); s=r.getrandbits(64) if i%3==0 else (one if i%3==1 else thousand)
        yield f'wide_{i}','safe_ratio',a,b,s

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    rows=[]; payload=[]; high=[]; counts={}
    for label,name,a,b,s in cases():
        status,value=outcome(a,b,s); admission=admitted(a,b,s);counts[admission]=counts.get(admission,0)+1
        row=[label,name,hexed(a),hexed(b),hexed(s),status,hexed(value),admission];rows.append(row)
        payload.append('\t'.join(row)+'\n')
        if all(map(finite,(a,b,s))) and rational(b)>0:
            exact=rational(a)/rational(b)*rational(s)
            d160=dec(exact,160);d220=dec(exact,220)
            with localcontext() as c:
                c.prec=160
                assert +d220==d160
            # Independent Decimal calculations start from exact input rationals, not rounded results.
            for p in (160,220):
                with localcontext() as c:
                    c.prec=p
                    da=dec(rational(a),p);db=dec(rational(b),p);ds=dec(rational(s),p)
                    actual=da/db*ds
                    if exact:assert abs((actual-dec(exact,p))/dec(exact,p))<D(10)**(-p+3)
            if admission=='ok' and exact:
                error=abs((rational(value)-exact)/exact)
                assert error<=F(1,1<<50)
            high.append(json.dumps({'id':label,'ideal160':str(d160),'ideal220':str(d220),'exact_numerator':str(exact.numerator),'exact_denominator':str(exact.denominator)},separators=(',',':'))+'\n')
    (out/'answers.tsv').write_text(''.join(payload));(out/'high_precision.jsonl').write_text(''.join(high))
    (out/'inputs.tsv').write_text(''.join('\t'.join(row[:5])+'\n' for row in rows))
    print(json.dumps({'cases':len(rows),'high_precision':len(high),'admission':counts},sort_keys=True))
if __name__=='__main__':main()
