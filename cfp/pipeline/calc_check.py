import json, numpy as np
D=json.load(open('cfp_base.json')); ks=np.arange(-60,61)
def pmf_at(tab,mu):
    mu=max(-35,min(35,mu)); a=np.floor(mu*2)/2+0.0; b=min(a+0.5,35)+0.0; f=0 if b==a else (mu-a)/0.5
    return (1-f)*np.array(tab[f'{a:.1f}'])+f*np.array(tab[f'{b:.1f}'])
def cover(mu,L,tab):
    pM=pmf_at(tab,mu); pL=pmf_at(tab,L)
    gt=lambda p,L:p[ks>L].sum(); at=lambda p,L:p[ks==L].sum() if float(L).is_integer() else 0
    push=at(pM,L); push0=at(pL,L); h=(1-push0)/2+gt(pM,L)-gt(pL,L); h=min(.995,max(.005,h)); return h,push,max(.005,1-h-push)
pay=lambda o:o/100 if o>0 else 100/abs(o)
w=D['weights']
for g in D['games']:
    fb=g['fallback']; Ls=[b['L'] for b in fb['books']]; cons=float(np.median(Ls)); tot=float(np.median([b['tot'] for b in fb['books']]))
    adj=w['st']*g['d_st']+w['rest']*max(-21,min(21,g['x_rest']))
    proj=-cons+adj; tab=D['pmf']['lo' if tot<48 else 'hi']
    print(f"{g['away']} @ {g['home']}: consensus home {cons:+} total {tot}  ST {w['st']*g['d_st']:+.2f} rest {w['rest']*g['x_rest']:+.2f} -> proj home margin {proj:+.2f}")
    for b in fb['books']:
        L=-b['L']; h,p,a=cover(proj,L,tab); oh=b.get('oh',-110) if abs(b['L'])>0 else -110; oa=b.get('oa',-110)
        oh=-110; oa=-110
        evh=h*pay(oh)-a; eva=a*pay(oa)-h
        print(f"   {b['title']:18s} home {b['L']:+}: home cov {h:.3f} push {p:.3f} away {a:.3f} | EV home {evh*100:+.1f}% away {eva*100:+.1f}%")
