/* The one-mind net and its search. Runs in short slices, so a newer question or a stop gets through. */
let M,clk,job=0,rate=100;
const breathe=()=>new Promise(r=>{const c=new MessageChannel();c.port1.onmessage=r;c.port2.postMessage(0)});
const result=()=>JSON.parse(M.ccall('web_result','string',[],[]));
function begin(q,timed,sims){
  new Float64Array(M.HEAPU8.buffer,clk,4).set(q.clk.flat());
  return M.ccall('web_begin','number',['string','string','number','number','number','number','number','number','number','number'],
    [q.fens[0],q.fens[1],clk,q.b,+!!q.partnerSits,+timed,sims,rate,q.movesToGo||35,+!!q.sit]);
}
async function answer(q){
  const me=job=q.id,t0=performance.now();
  if(!begin(q,!q.ms,1e6)){postMessage({id:q.id,done:true,move:null});return}
  let shown=t0,done=false;
  while(!done){
    const left=q.ms?q.ms-(performance.now()-t0):1e9;
    if(left<=0)break;
    done=!!M._web_run(Math.min(40,left));
    if(performance.now()-shown>200){shown=performance.now();postMessage({id:q.id,done:false,...result()})}
    await breathe();
    if(me!==job)return;
  }
  const r=result(),ms=performance.now()-t0;
  if(r.looks>20)rate=.7*rate+.3*r.looks/ms*1000;       // what a second buys on this device
  postMessage({id:q.id,done:true,ms,rate,...r});
}
onmessage=async e=>{
  const q=e.data;
  if(q.wasm){
    M=await OneMind({wasmBinary:q.wasm});
    const w=new Uint8Array(q.net),p=M._malloc(w.length);
    M.HEAPU8.set(w,p);
    const ok=M._web_load(p,w.length);
    M._free(p);clk=M._malloc(32);
    if(ok){
      const s='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1';
      const warm=ms=>{begin({fens:[s,s],clk:[[6e4,6e4],[6e4,6e4]],b:0},false,1e6);const t=performance.now();M._web_run(ms);return result().looks/(performance.now()-t)*1000};
      warm(60);rate=Math.max(5,warm(250));
    }
    postMessage({ready:!!ok,rate});
  }else if(q.stop)job=-1;
  else answer(q);
};
