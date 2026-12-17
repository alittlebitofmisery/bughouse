"""Check the value net and fit piece values on real bughouse games (rows from train/chesscom_import.py)."""
import glob,json,os,sys,numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DATA = sys.argv[1] if len(sys.argv) > 1 else 'data_cc'
NET = sys.argv[2] if len(sys.argv) > 2 else 'models/value.npz'
from bughouse_bot.valuenet import ValueNet, dense, featurize
rows=[dict(json.loads(l), game=f) for f in sorted(glob.glob(os.path.join(DATA, '*.jsonl'))) for l in open(f)]
rows=[r for r in rows if r['result']!=0.5]
y=np.array([r['result'] for r in rows],np.float32)
def counts(fen):
    b,rest=fen.split('[',1); hand=rest.split(']')[0]; stm=rest.split(']')[1].split()[0]
    v=[]
    for src in (b.split()[0],hand):
        for p in 'PNBRQ':
            d=src.count(p)-src.count(p.lower())
            v.append(d if stm=='w' else -d)
    return v
X=np.array([counts(r['fen']) for r in rows],np.float32)
pl=np.array([r['plies_left'] for r in rows])
def bce(p,t): p=np.clip(p,1e-6,1-1e-6); return float(-np.mean(t*np.log(p)+(1-t)*np.log(1-p)))
net=ValueNet.load(NET)
F=[featurize(r['fen']) for r in rows]
pn=np.concatenate([net.forward(dense(F[i:i+4096]))[0] for i in range(0,len(F),4096)]).ravel()
def fit(Xs,ys,l2=1e-3,it=3000):
    w=np.zeros(Xs.shape[1]); b=0.
    for _ in range(it):
        p=1/(1+np.exp(-(Xs@w+b))); g=Xs.T@(p-ys)/len(ys)+l2*w; w-=0.5*g; b-=0.5*np.mean(p-ys)
    return w,b
names=[f'board_{p}' for p in 'PNBRQ']+[f'hand_{p}' for p in 'PNBRQ']
games=sorted({r['game'] for r in rows}); rng=np.random.default_rng(0); val=set(rng.choice(games,len(games)//5,replace=False).tolist())
isval=np.array([r['game'] in val for r in rows])
for label,mask in [('all',np.ones(len(rows),bool)),('last 20 plies',pl<=20)]:
    tr=mask&~isval; va=mask&isval
    w,b=fit(X[tr],y[tr]); pm=1/(1+np.exp(-(X[va]@w+b)))
    print(f'== {label}: {mask.sum()} positions; val BCE coin 0.693, net {bce(pn[va],y[va]):.3f}, material fit {bce(pm,y[va]):.3f}')
    wf,_=fit(X[mask],y[mask])
    print('  logit per piece:',{n:round(float(v),3) for n,v in zip(names,wf)})
    print('  in pawns (board P=1):',{n:round(float(v/wf[0]),2) for n,v in zip(names,wf)})
