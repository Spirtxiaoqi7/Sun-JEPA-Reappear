"""Read existing public CSV measurements. Does not initialize any model or simulator."""
from pathlib import Path
import math,csv
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    if not __debug__:raise SystemExit('Run without -O')
    counts=read('paper/real_counts.csv')
    for r in counts:
        n,s,o=map(int,(r['trials'],r['success'],r['objects']))
        k=n//o
        assert n==k*o and n-s==int(r['fail'])
        assert math.isclose(100*s/n,float(r['exact_pct']),abs_tol=.00001)
        lo,hi=max(0,s-(k-1)*o),s//k
        assert (lo,hi)==(int(r['min_objects_all']),int(r['max_objects_all']))
        assert (math.ceil(s/k),min(s,o))==(int(r['min_objects_at_least_once']),int(r['max_objects_at_least_once']))
    main=[r for r in counts if r['table']=='3']
    assert len(main)==9
    for m in ['pi05','INTACT','CaP']:
        print('paper',m,[(r['domain'],r['success']+'/'+r['trials']) for r in main if r['method']==m])
    dataset=read('prototype/split.csv')
    assert len(dataset)==50 and sorted(int(x['episode']) for x in dataset)==list(range(50))
    for label,totals in [('train',(20,4230,4210,3590)),('test',(30,6300,6270,5340))]:
        part=[x for x in dataset if x['split']==label]
        assert all((int(q['episode'])<20)==(label=='train') for q in part)
        assert tuple([len(part)]+[sum(int(x[k]) for x in part) for k in ('frames','windows','nonpadded')])==totals
    runs=read('prototype/runs.csv')
    assert len({(r['arm'],r['seed']) for r in runs})==len(runs)==15
    groups=Counter(q['status'] for q in runs)
    assert groups==dict(complete=4,stopped=1,not_started=10)
    for r in runs:
        file='prototype/logs/'+r['arm']+'_'+r['seed']+'.csv'
        if r['status']=='not_started':
            assert not (ROOT/file).exists() and r['last_logged']=='0'
            continue
        data=read(file)
        steps=int(r['last_logged'])
        assert [int(q['step']) for q in data]==[1]+list(range(50,steps+1,50))
        assert all(math.isfinite(float(v)) for q in data for v in q.values())
        for q in data:
            val=sum(w*float(q[k]) for w,k in zip((1.,.10,.5,.5,.25),('direct','sigreg','aux_action','state','command')))
            assert abs(float(q['total'])-val)<1e-4
        assert r['parameters']=='18182414'
        if r['status']=='complete':assert steps==1800 and len(r['last_sha256'])==len(r['ema_sha256'])==64
        else:assert steps==700 and not r['last_sha256'] and not r['ema_sha256']
    for seed in ['3072','3073']:
        pair=[q for q in runs if q['seed']==seed and q['status']=='complete']
        assert len(pair)==2 and set(x['arm'] for x in pair)=={'direct','full'}
        assert all(len(set(q[k] for q in pair))==1 for k in ('init_hash','minibatch_hash','planned','batch'))
    print('PASS 4/15 complete, 1 interrupted, 10 unstarted. No formal evaluation scores.')
if __name__=='__main__':main()

