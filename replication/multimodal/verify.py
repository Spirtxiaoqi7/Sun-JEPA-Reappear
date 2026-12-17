"""Recompute case counts directly from public tabular measurements. Python stdlib only."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,math,statistics
P=Path(__file__).resolve().parent
def read(name):
    with (P/name).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def counts(f,keys,metrics):
    groups=defaultdict(Counter)
    for r in read(f):
        bucket=groups[tuple(r[k] for k in keys)]
        bucket['n']+=1
        for c in metrics:bucket[c]+=int(r[c])
    return groups
def colors(steps):
    d=f'color_edit/{steps}/'
    arms=['hybrid','vla'] if steps==1500 else ['hybrid','vla','joint']
    ledger={};summary=defaultdict(Counter)
    for r in read(d+'trials.csv'):
        arm,seed,name=(r[k] for k in ('arm','seed','method'))
        layout=int(r['geometry'])*2+int(r['red_side'])
        orig=int(r['original']);desired=1-orig
        flags=r['contact']
        assert len(flags)==int(r['steps']) and set(flags)<=set('0123')
        streak=[0,0];actual=-1
        for i,c in enumerate(flags):
            for j in (0,1):streak[j]=(streak[j]+1)*((int(c)>>j)&1)
            if max(streak)>=5:
                assert i==len(flags)-1 and streak.count(5)==1
                actual=streak.index(5)
        assert actual==int(r['color']) and (actual>=0 or len(flags)==42)
        key=(arm,seed,layout,orig,name)
        assert key not in ledger
        ledger[key]=actual
        summary[arm,name]['n']+=1
        summary[arm,name]['new' if actual==desired else 'old' if actual==orig else 'timeout']+=1
    assert len(ledger)==len(arms)*6400
    for r in read(d+'totals.csv'):
        name=r['method']
        if name=='true_word':
            assert int(r['new'])==summary[r['arm'],'unmodified']['old']
            continue
        assert all(summary[r['arm'],name][k]==int(r[k]) for k in ['n','new','old','timeout'])
    keep=[(s,i,j) for s in ('19','47','83','109','173') for i in range(64) for j in (0,1)
          if all(ledger[a,s,i,t,'unmodified']==t for a in arms for t in (0,1))]
    for r in read(d+'conditional.csv'):
        if r['subset']=='all_both_words' and r['method']!='true_word':
            assert len(keep)==int(r['n'])
            assert int(r['new'])==sum(ledger[r['arm'],s,i,j,r['method']]==1-j for s,i,j in keep)
    vectors={}
    for r in read(d+'test_delta.csv'):
        vectors[r['arm'],r['seed'],int(r['index'])]=[float(r[f'd{k}']) for k in range(32)]
    cos=defaultdict(list)
    for r in read(d+'geometry.csv'):
        arm,s,i=r['arm'],r['seed'],int(r['geometry'])
        x,y=vectors[arm,s,i*2],vectors[arm,s,i*2+1]
        q=sum(a*b for a,b in zip(x,y))/(math.hypot(*x)*math.hypot(*y))
        assert abs(float(r['cosine'])-q)<1e-6
        cos[arm].append(q)
    for r in read(d+'angles.csv'):
        if r['seed']=='all':
            v=cos[r['arm']]
            assert len(v)==160 and abs(statistics.median(v)-float(r['same_geometry_delta_median']))<1e-6
    print(steps,'rollouts',len(ledger),'fixed',[(a,summary[a,'global_raw']['new']) for a in arms],'common eligible',len(keep))
def main():
    if not __debug__:raise SystemExit('Run without -O')
    for s in [1500,4500]:colors(s)
    measures=('ok','strict','lifted','released','wrong','held')
    place=counts('place/headline_trials.csv',['arm'],measures)
    for r in read('place/headline.csv'):
        if r['case']=='shift':
            assert all(place[r['arm'],][m]==int(r[m]) for m in ['n',*measures])
    print('placement shift',sum(b['n'] for b in place.values()),'trials')
    small=counts('grasp/primary/trials.csv',['demos','arm','condition'],['ok','wrong'])
    assert sum(x['n'] for x in small.values())==97280
    for r in read('grasp/primary/conditions.csv'):
        g=small[r['demos'],r['model'],r['condition']]
        assert (g['ok'],g['n'],g['wrong'])==tuple(int(r[k]) for k in ['success','n','wrong'])
    long=counts('grasp/budget/trials.csv',['arm','condition'],['ok','wrong'])
    for r in read('grasp/budget/final.csv'):
        v=long[r['arm'],'normal']
        assert v['ok']==int(r['success']) and v['n']==int(r['n'])
    print('PASS grasp, placement and colour checks.')
if __name__=='__main__':main()

