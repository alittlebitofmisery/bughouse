// The page's rules against the C++ ones on random games, and the bot port against the Python one.
//   python3 play/test/bot_reference.py ENGINE GAME.json... > bot.json ; node play/test/check_rules_and_bot.js bot.json
const fs=require('fs'),path=require('path'),vm=require('vm'),dir=path.join(__dirname,'..');
const R=require(path.join(dir,'rules.js'));
(async()=>{
  const M=await require(path.join(dir,'onemind.js'))({locateFile:f=>path.join(dir,f)}),buf=M._malloc(20000);
  const str=()=>{let s='',p=buf;while(M.HEAPU8[p])s+=String.fromCharCode(M.HEAPU8[p++]);return s};
  let seed=7,n=0;const rnd=k=>(seed=(seed*1103515245+12345)%2147483648)%k;
  const key=s=>s.split(' ').slice(0,4).join(' ').replace(/\[(.*)\]/,(_,h)=>'['+[...h].sort().join('')+']');
  for(let g=0;g<60;g++){
    const bd=[R.setup(R.START),R.setup(R.START)];
    for(let i=0;i<160;i++){
      const b=rnd(2),B=bd[b],f=R.fen(B),mine=[];
      for(let z=0;z<64;z++){
        for(const p of 'PNBRQ')if(B.hand[B.w?p:p.toLowerCase()]&&R.legal(B,{drop:p,to:z}))mine.push(R.uci(B,{drop:p,to:z}));
        for(let a=0;a<64;a++){const m={from:a,to:z};if(B.sq[a]&&R.legal(B,m))for(const q of R.promotes(B,m)?'qrbn':[''])mine.push(R.uci(B,{...m,promo:q||undefined}))}
      }
      M.ccall('bh_legal','number',['string','number'],[f,buf]);
      const theirs=str().trim().split(' ').filter(Boolean);
      if(mine.sort().join()!==theirs.sort().join())throw Error('moves differ: '+f);
      if(!mine.length)break;
      const mv=mine[rnd(mine.length)];
      const code=M.ccall('bh_play','number',['string','string','number'],[f,mv,buf]);
      const cap=R.play(B,R.fromUci(mv));
      if(key(str())!==key(R.fen(B))||(code%10===9||code<0?'':'pnbrq'[code%10]||'')!==cap.toLowerCase()&&code>=0&&code!==9)throw Error(`after ${mv}: ${f}`);
      if(cap)bd[1-b].hand[cap]++;
      n++;
    }
  }
  console.log(n+' random moves: rules agree');
  if(!process.argv[2])return;
  let say;
  const ctx={FairyStockfish:o=>require(path.join(dir,'fairy.js'))({...o,wasmBinary:fs.readFileSync(path.join(dir,'fairy.wasm'))}),MessageChannel,postMessage:m=>say(m),console,setTimeout};
  vm.createContext(ctx);
  for(const f of ['rules.js','bot.js','fairy-worker.js'])vm.runInContext(fs.readFileSync(path.join(dir,f),'utf8'),ctx);
  await new Promise(r=>{say=r;ctx.onmessage({data:{wasm:1}})});
  const ref=JSON.parse(fs.readFileSync(process.argv[2]));let same=0,team=0,ms=0;
  for(const c of ref){
    ctx.c=c;const t=performance.now();
    const r=await vm.runInContext(`uciCmd('ucinewgame');{const s=new Map,search=async(f,n)=>{const k=n+f;if(!s.has(k)){const {move,best}=run(f,n,1);s.set(k,{cp:null,mate:null,...best[1],best:move,line:best[1]?.line||[]})}return s.get(k)};
      botMove(c.fen,c.pfen,null,c.need,{search,lines:async(f,k,n)=>{const {best}=run(f,n,k);return Object.keys(best).map(i=>best[i])}})}`,ctx);
    ms+=performance.now()-t;
    if(r.move===c.move)same++;else console.log('differs',c.fen,c.move,c.why,r.move,r.why);
    if(r.why)team++;
  }
  console.log(`${same} of ${ref.length} bot moves the same (${team} chosen for the partner's sake), ${(ms/ref.length).toFixed(0)} ms each`);
  if(same<ref.length)process.exit(1);
})();
