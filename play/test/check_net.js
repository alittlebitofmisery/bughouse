// Compares the browser build with the original:  node play/test/check_net.js ref.json
const fs=require('fs'),path=require('path'),dir=path.join(__dirname,'..');
(async()=>{
  const M=await require(path.join(dir,'onemind.js'))({locateFile:f=>path.join(dir,f)});
  const w=Buffer.from(fs.readFileSync(path.join(dir,'net.txt'),'latin1'),'base64'),p=M._malloc(w.length);
  M.HEAPU8.set(w,p);
  if(!M.ccall('web_load','number',['number','number'],[p,w.length]))throw Error('net did not load');
  M._free(p);
  const clk=M._malloc(32),ref=JSON.parse(fs.readFileSync(process.argv[2]));
  const go=(c,sims,rate)=>{
    new Float64Array(M.HEAPU8.buffer,clk,4).set(c.clk);
    M.ccall('web_begin','number',['string','string','number','number','number','number','number','number','number','number'],[c.fens[0],c.fens[1],clk,c.b,0,c.timed,sims,rate,35,1]);
  },res=()=>JSON.parse(M.ccall('web_result','string',[],[]));
  let same=0,close=0,worst=0,looks=0,ms=0;
  for(const c of ref){
    go({...c,timed:0},0,100);M._web_run(1e9);
    worst=Math.max(worst,Math.abs(res().win-c.first));
    go(c,60,100);const t=performance.now();M._web_run(1e9);ms+=performance.now()-t;
    const r=res();looks+=r.looks+1;
    const best=Math.max(...Object.values(c.looks),0),mine=r.top[0];
    if(r.looks===c.done&&(c.looks[mine.m]||0)===mine.n)same++;
    if(r.looks===c.done&&(c.looks[mine.m]||0)>=.9*best)close++;
  }
  console.log(`${ref.length} searches: ${same} with exactly the same looks for the top move, ${close} with the same or an equally good top move`);
  console.log(`largest difference in the first win chance ${worst.toFixed(5)}; ${(looks/ms*1000).toFixed(0)} looks a second`);
  if(close<ref.length*.97||worst>.01)process.exit(1);
})();
