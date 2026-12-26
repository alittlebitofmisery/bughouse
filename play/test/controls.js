// Pause, take back, time running out, dragging, drops, promotion, no clocks, hints:  node play/test/controls.js URL [shots dir]
const {chromium}=require('playwright'),assert=require('assert');
(async()=>{
  const [url,dir]=process.argv.slice(2),br=await chromium.launch(),bad=[];
  const open=async(set,size={width:1280,height:800})=>{
    const c=await br.newContext({viewport:size}),pg=await c.newPage();
    pg.on('pageerror',e=>bad.push(e.stack));
    await pg.addInitScript(s=>{if(!localStorage.getItem('bughouse-play'))localStorage.setItem('bughouse-play',s)},JSON.stringify(set));
    await pg.goto(url);await pg.waitForFunction(()=>!document.getElementById('go').disabled,null,{timeout:30000});
    return pg;
  };
  const sq=(b,n)=>`.bd:nth-child(${b+1}) .board [data-s="${n.charCodeAt(0)-97+8*(n[1]-1)}"]`,G=(pg,f)=>pg.evaluate(f);
  // times from the dialog, and dragging a piece
  let pg=await open({});
  await pg.click('#new');await pg.fill('#mine','7');await pg.fill('#nets','0.5');
  if(dir)await pg.screenshot({path:dir+'/dialog.png'});
  await pg.click('#frm .main');
  const c0=await G(pg,()=>__play.G.clk);assert.deepEqual(c0,[[420000,30000],[30000,420000]]);
  const a=await pg.locator(sq(0,'e2')).boundingBox(),z=await pg.locator(sq(0,'e4')).boundingBox();
  await pg.mouse.move(a.x+20,a.y+20);await pg.mouse.down();await pg.mouse.move(a.x+20,a.y-20,{steps:3});await pg.mouse.move(z.x+20,z.y+20,{steps:3});await pg.mouse.up();
  assert.equal(await G(pg,()=>__play.G.log.find(m=>m.by==='you')?.text),'e4');
  await pg.waitForFunction(()=>__play.G.log.some(m=>m.by==='net'&&m.b===0),null,{timeout:8000});
  // pause holds the clocks and the net; take back returns to our move
  await pg.click('#go');const p1=await G(pg,()=>JSON.stringify([__play.G.clk,__play.G.log.length]));await pg.waitForTimeout(700);
  assert.equal(await G(pg,()=>JSON.stringify([__play.G.clk,__play.G.log.length])),p1);
  await pg.click('#back');assert.equal(await G(pg,()=>__play.G.log.some(m=>m.by==='you')),false);
  assert.equal(await G(pg,()=>__play.G.bd[0].sq[12]),'P');
  await pg.click('#more');assert.ok(await G(pg,()=>__play.G.clk[0][0])>470000);
  // time running out
  await G(pg,()=>{__play.G.clk[0][0]=600});await pg.click('#go');await pg.waitForFunction(()=>__play.G.over,null,{timeout:5000});
  assert.deepEqual(await G(pg,()=>[__play.G.over.how,__play.G.over.loser]),['time',0]);
  await pg.click('#go');assert.equal(await G(pg,()=>__play.G.over),null);
  // hints from each source, a drop, a promotion; no clocks
  pg=await open({clocks:false,hint:true,src:'fairy',seats:'0',pace:.3});
  await G(pg,()=>{const g=__play.G;g.bd[0]=setup('r2qkb1r/ppP2ppp/2n5/8/8/8/PPP2PPP/RNBQKB1R[NNq] w KQkq - 0 9')});
  for(const s of ['bot','net','fairy']){
    await pg.selectOption('#hsrc',s);await pg.waitForFunction(()=>__play.tips[0]?.done||__play.tips[0]&&__play.S.src==='net',null,{timeout:20000});
    console.log(s,await pg.textContent('.bd:nth-child(1) .hint'));
    if(dir&&s==='bot')await pg.screenshot({path:dir+'/hint.png'});
  }
  await pg.click('.bd:nth-child(1) .one [data-p=N]');await pg.click(sq(0,'d6'));
  assert.equal(await G(pg,()=>__play.G.bd[0].sq[43]),'N');
  await pg.waitForFunction(()=>__play.G.bd[0].w||__play.G.over,null,{timeout:8000});
  await G(pg,()=>{const g=__play.G;g.over=null;g.bd[0]=setup('r2qkb1r/ppP2ppp/2n5/8/8/8/PPP2PPP/RNBQKB1R[NNq] w KQkq - 0 9')});await pg.click('#hon');
  await pg.click(sq(0,'c7'));await pg.click(sq(0,'d8'));await pg.click('[data-q=n]');
  assert.deepEqual(await G(pg,()=>[__play.G.bd[0].sq[59],__play.G.bd[1].hand.q]),['N',1]);
  // premoves: the net is held by a long fixed think, so there is time to queue
  for(const touch of [false,true]){
    const c=await br.newContext({viewport:{width:1280,height:800},hasTouch:touch});pg=await c.newPage();pg.on('pageerror',e=>bad.push(e.stack));
    await pg.addInitScript(()=>localStorage.setItem('bughouse-play',JSON.stringify({pace:3})));
    await pg.goto(url);await pg.waitForFunction(()=>!document.getElementById('go').disabled,null,{timeout:30000});
    const tap=s=>touch?pg.tap(s):pg.click(s),two=async(x,y)=>{await tap(x);await tap(y)},pre=()=>G(pg,()=>__play.pre[0].length);
    await two(sq(0,'e2'),sq(0,'e4'));
    await two(sq(0,'g1'),sq(0,'f3'));await two(sq(0,'f1'),sq(0,'c4'));assert.equal(await pre(),2);
    assert.equal(await pg.locator(sq(0,'c4')+' svg').count(),1);                    // shown where they will be
    if(dir&&!touch)await pg.screenshot({path:dir+'/premove.png'});
    await tap(sq(0,'e5'));assert.equal(await pre(),0);                              // an empty square clears them
    await two(sq(0,'g1'),sq(0,'f3'));await tap('[data-unpre]');assert.equal(await pre(),0);
    await two(sq(0,'g1'),sq(0,'f3'));await two(sq(0,'b1'),sq(0,'c3'));
    const seat=()=>G(pg,()=>__play.G.log.filter(m=>m.b===0&&m.by==='you').map(m=>m.text).join(' '));
    await pg.waitForFunction(()=>__play.G.log.filter(m=>m.b===0&&m.by==='you').length===3,null,{timeout:12000});
    assert.equal(await seat(),'e4 Nf3 Nc3');
    const spent=await G(pg,()=>{const l=__play.G.log.filter(m=>m.b===0&&m.by==='you');return l[0].clk-l[2].clk});assert.ok(spent>=199&&spent<260,'premoves cost '+spent);
    // an illegal premove goes, with the queue behind it: king into our own pawn's square never becomes legal
    await two(sq(0,'e1'),sq(0,'d2'));await two(sq(0,'a2'),sq(0,'a3'));assert.equal(await pre(),2);
    await pg.waitForFunction(()=>__play.G.bd[0].w,null,{timeout:8000});assert.equal(await pre(),0);assert.equal(await seat(),'e4 Nf3 Nc3');
    // a piece picked up during the net's think can be dropped after its reply
    await two(sq(0,'a2'),sq(0,'a3'));
    if(!touch){
      const p=await pg.locator(sq(0,'h2')).boundingBox(),q=await pg.locator(sq(0,'h3')).boundingBox();
      await pg.mouse.move(p.x+20,p.y+20);await pg.mouse.down();await pg.mouse.move(q.x+20,q.y+15,{steps:4});
      await pg.waitForFunction(()=>__play.G.bd[0].w,null,{timeout:8000});await pg.mouse.up();
      assert.equal(await seat(),'e4 Nf3 Nc3 a3 h3');
    }
    await c.close();
  }
  console.log('premoves work');
  // phone size
  pg=await open({hint:true,src:'bot'},{width:390,height:700});await pg.waitForFunction(()=>__play.tips[0]?.done,null,{timeout:20000});
  assert.equal(await G(pg,()=>document.documentElement.scrollWidth),390);
  if(dir)await pg.screenshot({path:dir+'/phone.png'});
  await pg.click('.mini .board');assert.equal(await G(pg,()=>[...document.querySelectorAll('.bd')].findIndex(e=>!e.classList.contains('mini'))),1);
  assert.deepEqual(bad,[]);console.log('all controls work');await br.close();
})().catch(e=>{console.error(e);process.exit(1)});
