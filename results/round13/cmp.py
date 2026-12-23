import json,glob,os,collections
r=collections.defaultdict(lambda:[0,0,0,0])
for f in glob.glob('results/round13/*.json'):
    b=os.path.basename(f); n,rest=b.split('_seed'); c='results/round9/needprobe15k_seed'+rest
    d=json.load(open(f))['tally']; e=json.load(open(c))['tally']
    x=r[n]; x[0]+=d.get('planner',0); x[1]+=d.get('baseline',0); x[2]+=e.get('planner',0); x[3]+=e.get('baseline',0)
for n,x in sorted(r.items()): print(f'{n:10s} {x[0]}-{x[1]}  vs best {x[2]}-{x[3]}')
