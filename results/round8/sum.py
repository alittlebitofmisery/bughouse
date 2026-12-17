import json,glob,collections
t=collections.defaultdict(lambda:[0,0]); st=collections.defaultdict(collections.Counter)
for f in glob.glob('/tmp/f7/chunks/*.json'):
    n=f.split('/')[-1].split('_seed')[0]; d=json.load(open(f))
    t[n][0]+=d['tally'].get('planner',0); t[n][1]+=d['tally'].get('baseline',0)
    st[n].update({k:v for k,v in d['totals']['planner'].items() if k.startswith('plan_')})
for n,(w,l) in sorted(t.items()): print(f'{n:10s} {w}-{l}', dict(st[n]))
