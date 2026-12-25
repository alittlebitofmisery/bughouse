/* Hints from Fairy-Stockfish, alone or inside the earlier bot. One search at a time; a newer question drops the older one. */
let M,out=[],job=0;
const uciCmd=s=>M.ccall('fsf_command',null,['string'],[s]);
const breathe=()=>new Promise(r=>{const c=new MessageChannel();c.port1.onmessage=r;c.port2.postMessage(0)});
function read(k){                              // the last full report for each of the k best moves
  const best={};let move=null;
  for(const l of out){
    const w=l.split(' ');
    if(w[0]==='bestmove'){move=/^(\(none\)|0000)$/.test(w[1])?null:w[1];continue}
    const at=n=>w.indexOf(n);
    if(w[0]!=='info'||at('score')<0||at('nodes')<0||at('lowerbound')>0||at('upperbound')>0)continue;
    const kind=w[at('score')+1],v=+w[at('score')+2],pv=at('pv');
    if(k>1&&pv<0)continue;
    best[at('multipv')>0?+w[at('multipv')+1]:1]={cp:kind==='cp'?v:null,mate:kind==='mate'?v:null,depth:+w[at('depth')+1],line:pv<0?[]:w.slice(pv+1)};
  }
  return {move,best};
}
function run(f,nodes,k){
  if(k>1)uciCmd('setoption name MultiPV value '+k);
  out=[];uciCmd('position fen '+f);uciCmd('go nodes '+nodes);
  if(k>1)uciCmd('setoption name MultiPV value 1');
  return read(k);
}
async function answer(q){
  const me=job=q.id,seen=new Map;
  const step=async()=>{await breathe();if(me!==job)throw 'old'};
  const search=async(f,n)=>{
    const key=n+f;
    if(!seen.has(key)){await step();const {move,best}=run(f,n,1);seen.set(key,{cp:null,mate:null,depth:0,...best[1],best:move,line:best[1]?.line[0]===move?best[1].line:move?[move]:[]})}
    return seen.get(key);
  };
  const lines=async(f,k,n)=>{await step();const {best}=run(f,n,k);return Object.keys(best).sort((a,b)=>a-b).map(i=>best[i])};
  const say=(x,done)=>postMessage({id:q.id,done,...x});
  try{
    if(q.source==='fairy'){
      for(const n of [50000,300000,1500000]){const r=await search(q.fen,n);say({move:r.best,r,line:r.line},n>1e6);if(!r.best||r.mate>0)break}
      return;
    }
    const first=await search(q.fen,20000);
    say({move:first.best,r:first,line:first.line},false);
    const need=q.partnerToMove?await wants(q.other,search):null;
    say(await botMove(q.fen,q.other,q.clocks,need,{search,lines}),true);
  }catch(e){if(e!=='old')throw e}
}
onmessage=async e=>{
  const q=e.data;
  if(q.wasm){
    M=await FairyStockfish({wasmBinary:q.wasm,print:l=>out.push(l),printErr:()=>{}});
    uciCmd('setoption name UCI_Variant value bughouse');uciCmd('setoption name Hash value 16');
    postMessage({ready:true});
  }else if(q.stop)job=-1;
  else answer(q);
};
