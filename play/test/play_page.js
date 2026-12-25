// Plays a game on the page through clicks: the human side plays the hints (or random moves).  node play/test/play_page.js URL [seconds] [WxH] [shots dir]
const {chromium}=require('playwright');
(async()=>{
  const [url,secs='40',size='1280x800',dir='']=process.argv.slice(2),[width,height]=size.split('x').map(Number);
  const set=JSON.parse(process.env.SET||'{}');
  const br=await chromium.launch(),pg=await br.newPage({viewport:{width,height},hasTouch:width<700,isMobile:width<700}),bad=[];
  pg.on('pageerror',e=>bad.push(e.stack));pg.on('console',m=>m.type()==='error'&&!/ERR_/.test(m.text())&&bad.push(m.text()));
  await pg.addInitScript(s=>localStorage.setItem('bughouse-play',s),JSON.stringify(set));
  const shot=n=>dir&&pg.screenshot({path:`${dir}/${n}.png`});
  await pg.goto(url);
  await pg.waitForFunction(()=>!document.getElementById('go').disabled,null,{timeout:20000}).catch(async()=>{console.log('not ready',await pg.textContent('#msg'),bad);process.exit(1)});
  await shot('start');await pg.click('#go');
  const t0=Date.now();let n=0,mid=false;
  while(Date.now()-t0<secs*1000){
    const st=await pg.evaluate(()=>({over:__play.G.over,n:__play.G.log.length}));
    if(st.over)break;
    if(!mid&&st.n>24){mid=true;await shot('mid')}
    const b=await pg.evaluate(()=>{                       // one legal move of ours, as squares to click
      for(const b of [0,1]){
        const B=__play.G.bd[b],el=document.querySelectorAll('.bd')[b];
        if(!el.classList.contains('mine')||__play.S.hint&&!__play.tips[b])continue;
        let m=__play.tips[b]?.m;
        if(!m){const all=[];for(let z=0;z<64;z++){for(const p of 'PNBRQ')if(B.hand[B.w?p:p.toLowerCase()]&&legal(B,{drop:p,to:z}))all.push({drop:p,to:z});for(let a=0;a<64;a++)if(B.sq[a]&&legal(B,{from:a,to:z}))all.push({from:a,to:z})}m=all[Math.random()*all.length|0]}
        if(m)return {b,m,promo:promotes(B,m),mini:el.classList.contains('mini')&&innerWidth<700};
      }
    });
    if(!b){await pg.waitForTimeout(60);continue}
    const S=`.bd:nth-child(${b.b+1}) `,o={timeout:1500,force:true};
    try{
      if(b.mini)await pg.click(S+'.board',o);
      await pg.click(S+(b.m.drop?`.one [data-p=${b.m.drop}]`:`.board [data-s="${b.m.from}"]`),o);
      await pg.click(S+`.board [data-s="${b.m.to}"]`,o);
      if(b.promo)await pg.click(S+'[data-q=q]',o);
      n++;
    }catch{}
  }
  await shot('end');
  const r=await pg.evaluate(()=>({over:__play.G.over,moves:__play.G.log.length,mine:__play.G.log.filter(m=>m.by==='you').length,clk:__play.G.clk,msg:document.getElementById('msg').textContent,views:__play.views,wide:document.documentElement.scrollWidth-innerWidth,bpgn:__play.bpgn().slice(0,500)}));
  console.log(JSON.stringify(r,null,1));console.log('clicked moves',n,'errors',bad);
  await br.close();process.exit(bad.length||r.wide>0?1:0);
})();
