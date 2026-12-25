/* The best bot before the net, for hints: Fairy-Stockfish plus the layer that sees both boards.
   A port of the recommended setting in README.md (bughouse_bot/planner.py and team.py, version 2, material judge).
   search(fen,nodes) and lines(fen,k,nodes) come from the caller. Runs in a worker, so rules.js is loaded before it. */
const HAND={P:1,N:2,B:2,R:2,Q:4};
const BOT={probe:2000,need:15000,budget:300000,cands:5,margin:.05,pieceWp:.04,queenK:.7,needBonus:.3,settle:6,losing:-600,safety:1500,floor:2000};
const winProb=r=>r.mate!=null?+(r.mate>0):1/(1+10**(-(r.cp||0)/400));
const give=(f,p)=>f.replace(']',p+']');
const toMove=f=>f.split(']')[1].trim()[0];

function exposure(f,white){                    // empty squares next to this king
  const b=setup(f),k=b.sq.indexOf(white?'K':'k');let n=0;
  if(k>=0)for(let r=-1;r<2;r++)for(let c=-1;c<2;c++){const R=(k>>3)+r,C=(k&7)+c;if((r||c)&&R>=0&&R<8&&C>=0&&C<8&&!b.sq[R*8+C])n++}
  return n;
}
function flows(f,line){                        // what each side captures along a line, until the trades stop
  const b=setup(f),mine=[],theirs=[];
  for(const [i,t] of line.slice(0,BOT.settle).entries()){
    const m=fromUci(t);
    if(!legal(b,m))break;
    const cap=play(b,m);
    if(cap)(i%2?theirs:mine).push(cap);else if(i>=1)break;
  }
  return [mine,theirs];
}
function partnerGain(pf,partnerWhite,toUs,toThem){
  const val=(c,target)=>{const p=c.toUpperCase();let v=HAND[p];if(p==='Q')v=Math.max(v/2,v+BOT.queenK*(exposure(pf,target)-2));return v};
  let u=0;
  for(const c of toUs)u+=val(c,!partnerWhite);
  for(const c of toThem)u-=val(c,partnerWhite);
  return BOT.pieceWp*u;
}
async function pieceThat(f,test,nodes,search){ // the first piece in hand that would change everything
  const w=toMove(f)==='w';
  for(const p of 'PNBRQ')if(test(await search(give(f,w?p:p.toLowerCase()),nodes)))return p;
  return null;
}
const wins=r=>r.mate!=null&&r.mate>0,dead=r=>r.mate!=null&&r.mate<0;

// What the bot would ask its partner for in this position, if anything.
async function wants(f,search){
  const r=await search(f,BOT.probe);
  if(wins(r)||r.cp!=null&&r.cp<=BOT.losing)return null;
  return dead(r)?pieceThat(f,x=>!dead(x),BOT.probe,search):pieceThat(f,wins,BOT.need,search);
}

// Returns {move, r, line, why, sit}. sit: a reason to wait before moving, or null.
async function botMove(f,pf,clocks,partnerNeed,{search,lines}){
  const white=toMove(f)==='w',probe=await search(f,BOT.probe);
  if(wins(probe)&&probe.best)return {move:probe.best,r:probe,line:[probe.best],why:'',sit:null};
  let sit=null;
  const lead=clocks?clocks.me-clocks.opp:0,canSit=clocks&&lead>BOT.safety+100&&clocks.me>2*BOT.safety;
  if(dead(probe)){
    const p=await pieceThat(f,x=>!dead(x),BOT.probe,search);
    sit={kind:'mated',piece:p};
  }else if(probe.cp!=null&&probe.cp<=BOT.losing){if(canSit)sit={kind:'losing'}}
  else{const p=await pieceThat(f,wins,BOT.need,search);if(p)sit={kind:'need',piece:p}}
  const anchor=await search(f,BOT.budget),mine=await lines(f,BOT.cands,BOT.budget);
  const own={move:anchor.best||mine[0]?.line[0]||null,r:anchor,line:anchor.line,why:'',sit};
  if(!mine.length||!anchor.best)return own;
  const top=winProb(mine[0]);
  let best=null;
  for(const r of mine){
    if(dead(r))continue;
    const [a,b]=flows(f,r.line),loss=top-winProb(r);
    let gain=partnerGain(pf,!white,a,b);
    if(partnerNeed&&a.some(c=>c.toUpperCase()===partnerNeed))gain+=BOT.needBonus;
    const v=gain-loss;
    if(!best||v>best.v||v===best.v&&r.line[0]>best.r.line[0])best={v,gain,r,a};
  }
  if(best&&best.r.line[0]!==anchor.best&&best.gain>0&&best.v>BOT.margin)
    return {move:best.r.line[0],r:best.r,line:best.r.line,why:'team',sends:best.a.map(c=>c.toUpperCase()),instead:anchor.best,sit};
  return own;
}
if(typeof module==='object')module.exports={botMove,wants,winProb};
