/* The page: the game, its clocks, the boards, and the workers that run the net and the hints.
   Board 0 is on the left. Team 0 is White on the left and Black on the right; team 1 is the other way round. */
{
const $=i=>document.getElementById(i),SIDE=['Left','Right'],KIND='QRBNP',NAME={P:'pawn',N:'knight',B:'bishop',R:'rook',Q:'queen'};
const DEF={team:0,seats:'both',clocks:true,mine:3,nets:3,inc:0,pace:0,sit:true,hint:false,src:'bot'};
let S={...DEF};
try{S={...S,...JSON.parse(localStorage.getItem('bughouse-play')||'{}')}}catch{}
const keep=()=>{try{localStorage.setItem('bughouse-play',JSON.stringify(S))}catch{}};

/* ---- the game ---- */
let G,sel=null,drag=null,ask=null,focus=0,ready=false,files={},nid=0;
const now=()=>performance.now();
const team=(b,w)=>w?b:1-b, human=(b,w)=>team(b,w)===S.team&&(S.seats==='both'||+S.seats===b);
const myTurn=b=>!G.over&&human(b,G.bd[b].w);
const mySide=b=>human(b,true)?true:human(b,false)?false:null;      // the colour you play on this board: true for White
const left=(b,k)=>G.clk[b][k]-(G.state==='run'&&S.clocks&&(G.bd[b].w?0:1)===k?now()-G.since[b]:0);
const allClocks=()=>[0,1].map(b=>[left(b,0),left(b,1)]);

function fresh(){
  const start=(b,w)=>60000*(team(b,w)===S.team?S.mine:S.nets);
  G={bd:[setup(START),setup(START)],clk:[0,1].map(b=>[start(b,true),start(b,false)]),since:[0,0],state:'ready',over:null,log:[],back:[],last:[null,null]};
  resetViews();
}
let pre=[[],[]],sits=[false,false],timers=[0,0],views=[null,null],tips=[null,null],win=null;
function resetViews(){pre=[[],[]];sits=[false,false];views=[null,null];tips=[null,null];win=null;sel=ask=null;dropDrag();focus=S.seats==='both'?focus:+S.seats}
function freeze(){                             // stop the clocks and the net
  if(G.state==='run'){G.clk=allClocks();G.state='pause'}
  for(const b of [0,1])quiet(b);
}
function run(){
  if(G.over||!ready)return;
  G.state='run';G.since=[now(),now()];
  netTurn(0);netTurn(1);draw();
}
const snap=who=>({bd:G.bd.map(copy),clk:allClocks(),log:G.log.length,last:[...G.last],who});
function move(b,m,by){
  const B=G.bd[b],k=B.w?0:1;
  if(G.over||left(b,k)<=0&&S.clocks||!legal(B,m))return;
  G.back.push(snap(by));
  if(G.back.length>400)G.back.shift();
  if(S.clocks){G.clk[b][k]=left(b,k)+S.inc*1000;G.since[b]=now()}
  const text=san(B,m),label=(B.ply>>1)+1+(b?'Bb':'Aa')[k],cap=play(B,m);
  G.log.push({b,k,text,label,by,clk:G.clk[b][k],win:by==='net'?views[b]?.win:null});
  G.last[b]=m;
  if(cap)G.bd[1-b].hand[cap]++;
  if(sel?.b===b&&(by==='you'||!holds(B,sel))){sel=null;dropDrag()}      // a piece picked up while the net thought stays in hand
  if(ask?.b===b)ask=null;
  quiet(b);
  if(checked(B,B.w)&&stuck(B))return end(team(b,B.w),'mate',b);
  if(!S.clocks&&stuck(B)&&stuck(G.bd[1-b]))return end(-1,'stuck',b);
  netTurn(b);
  if(cap&&(sits[1-b]||!busy[1-b]))netTurn(1-b);      // a waiting player looks again when a piece lands
  tip(b);if(cap||S.src==='net')tip(1-b);
  draw();
  if(pre[b].length&&myTurn(b))playPre(b);
}
function end(loser,how,b){
  freeze();pre=[[],[]];G.state='over';G.over={loser,how,b};sel=null;tips=[null,null];
  draw();
}
function takeBack(){
  let s;
  if(!G.back.some(x=>x.who==='you'))return;
  const was=G.state;
  freeze();
  do s=G.back.pop();while(s.who!=='you');
  G.bd=s.bd;G.clk=s.clk;G.log.length=s.log;G.last=s.last;G.over=null;
  resetViews();G.state='pause';
  if(was==='run')run();
  hints();draw();
}

/* ---- premoves: queued while it is not your turn, checked when it is ---- */
const PRE_MS=100;                              // what a premove costs, the same least time the net's own moves take
const holds=(B,s)=>s.drop?B.hand[B.w?s.drop:s.drop.toLowerCase()]>0:!!B.sq[s.from]&&isW(B.sq[s.from])===B.w;
function seen(b){                              // the board as you see it: with your premoves already made
  const w=mySide(b),B=G.bd[b];
  if(w===null||myTurn(b)||G.over)return B;
  const V=copy(B);V.w=w;V.ep=-1;
  for(const m of pre[b]){play(V,m);V.w=w;V.ep=-1}
  return V;
}
function canPre(V,m){                          // could this piece ever go there, whatever stands in the way
  if(!holds(V,m))return false;
  if(m.drop)return !(m.drop==='P'&&(m.to>>3)%7===0);
  const a=m.from,z=m.to,p=V.sq[a].toLowerCase(),dx=Math.abs((z&7)-(a&7)),up=((z>>3)-(a>>3))*(V.w?1:-1),dy=Math.abs(up);
  if(a===z)return false;
  if(p==='p')return dx<2&&up===1||!dx&&up===2&&(a>>3)===(V.w?1:6);
  if(p==='n')return dx*dy===2;
  if(p==='k')return dx<2&&dy<2||!dy&&dx===2&&a===(V.w?4:60)&&V.castle.includes((z>a?'k':'q')[V.w?'toUpperCase':'toString']());
  return p!=='b'&&(!dx||!dy)||p!=='r'&&dx===dy;
}
function playPre(b){
  const m=pre[b].shift(),B=G.bd[b],k=B.w?0:1;
  if(G.state!=='run'||!holds(B,m)||!legal(B,m)){pre[b]=[];draw();return}
  if(S.clocks)G.clk[b][k]-=PRE_MS;
  move(b,m,'you');
}
function unPre(b){pre[b]=[];if(sel?.b===b)sel=null;dropDrag();draw()}

/* ---- workers ---- */
const nets=[null,null],helpers=[null,null],ids=[0,0],busy=[false,false],hid=[0,0];
let helperSrc='';
function worker(kind,got){
  const code=kind==='net'?[files['onemind.js'],files['net-worker.js']]:[files['fairy.js'],files['rules.js'],files['bot.js'],files['fairy-worker.js']];
  const u=URL.createObjectURL(new Blob([code.join('\n;\n')],{type:'text/javascript'})),w=new Worker(u);
  w.up=new Promise((ok,no)=>{
    w.onmessage=e=>{if(e.data.ready!==undefined){e.data.ready?ok(w):no(Error('The net file could not be read.'));w.onmessage=x=>got(x.data)}};
    w.onerror=e=>{e.preventDefault();no(Error(e.message||'An engine stopped.'));$('msg').textContent='An engine stopped working. Reload the page to go on.'};
  });
  w.postMessage(kind==='net'?{wasm:files['onemind.wasm'],net:files['net.txt']}:{wasm:files['fairy.wasm']});
  return w;
}
function quiet(b){ids[b]=0;busy[b]=sits[b]=false;clearTimeout(timers[b]);nets[b]?.postMessage({stop:1})}
function shownClocks(){                        // the net learned on 1-minute games: longer clocks are scaled down to that
  if(!S.clocks)return {clk:[[6e4,6e4],[6e4,6e4]],scale:1};
  const c=allClocks(),scale=Math.min(1,6e4/Math.max(...c.flat(),1));
  return {clk:c.map(x=>x.map(t=>Math.max(1,t*scale))),scale};
}
function netTurn(b){
  const B=G.bd[b],o=1-b;
  if(G.state!=='run'||human(b,B.w))return;
  quiet(b);
  if(stuck(B))return;
  const {clk,scale}=shownClocks(),mine=team(b,B.w);
  let ms=S.pace*1000||(S.clocks?0:1500);
  if(ms&&S.clocks)ms=Math.min(ms,left(b,B.w?0:1)*.2);
  busy[b]=true;ids[b]=++nid;
  nets[b].postMessage({id:nid,fens:G.bd.map(fen),clk,b,ms,movesToGo:35*scale,sit:S.sit&&S.clocks,partnerSits:sits[o]&&team(o,G.bd[o].w)===mine});
}
function fromNet(b,r){
  if(r.id!==ids[b]||G.state!=='run')return;
  if(r.move)look(b,r);
  if(!r.done){drawThink();return}
  busy[b]=false;
  if(!r.move)return;
  const id=ids[b],go=(f,t)=>{timers[b]=setTimeout(()=>{if(id===ids[b]&&G.state==='run')f()},t)};
  if(r.move==='wait'){sits[b]=true;go(()=>netTurn(b),500);draw();return}
  const m=fromUci(r.move);
  go(()=>move(b,m,'net'),Math.max(0,100-r.ms));
}
function story(list){                          // moves on both boards as readable text; captures cross over
  const bd=G.bd.map(copy),out=[];
  for(const [b,t] of list){
    if(t==='wait'){out.push([b,'waits']);continue}
    const m=fromUci(t);
    if(!legal(bd[b],m))break;
    out.push([b,san(bd[b],m)]);
    const c=play(bd[b],m);if(c)bd[1-b].hand[c]++;
  }
  return out;
}
const said=(B,t)=>t==='wait'?'Wait':san(B,fromUci(t));
function look(b,r){
  const B=G.bd[b],t=team(b,B.w),all=Math.max(1,r.looks);
  win=t===S.team?1-r.win:r.win;
  views[b]={win,own:r.win,pal:t===S.team,looks:r.looks,ms:r.ms,move:said(B,r.move),top:r.top.slice(0,3).map(x=>({t:said(B,x.m),share:r.looks?x.n/all:x.p})),line:story(r.line).slice(1,5)};
}

/* ---- best-move hints ---- */
function hints(){tip(0);tip(1)}
function tip(b){
  tips[b]=null;hid[b]=0;
  const w=helpers[b];
  if(!S.hint||!myTurn(b)||stuck(G.bd[b])){w?.postMessage({stop:1});return}
  if(helperSrc!==(S.src==='net'?'net':'fairy')){
    helpers.forEach(x=>x?.terminate());helpers.fill(null);helperSrc=S.src==='net'?'net':'fairy';
  }
  if(!files['fairy.js'])return;
  const h=helpers[b]??=worker(helperSrc,x=>fromHelper(b,x)),id=hid[b]=++nid;
  h.up.then(()=>{
    if(id!==hid[b])return;
    const B=G.bd[b],O=G.bd[1-b],k=B.w?0:1;
    if(S.src==='net')h.postMessage({id,fens:G.bd.map(fen),clk:shownClocks().clk,b,ms:8000});
    else h.postMessage({id,source:S.src,fen:fen(B),other:fen(O),partnerToMove:team(1-b,O.w)===S.team,clocks:S.clocks?{me:left(b,k),opp:left(b,1-k)}:null});
  },()=>{});
}
function fromHelper(b,r){
  if(r.id!==hid[b]||!r.move||r.move==='wait')return;
  const B=G.bd[b],m=fromUci(r.move);
  if(!legal(B,m))return;
  const other=S.seats==='both'?'your other board':'your partner';
  let score,line,note='';
  if(S.src==='net'){score=Math.round(r.win*100)+'% to win';line=r.line.filter(x=>x[0]===b).map(x=>x[1]);note=r.looks+' looks'}
  else{
    const x=r.r;score=x.mate!=null?(x.mate>0?'mate in '+x.mate:'mated in '+-x.mate):(x.cp>0?'+':'')+(x.cp/100).toFixed(1);line=r.line;
    if(r.why==='team')note=(r.sends.length?`Sends ${other} a ${r.sends.map(p=>NAME[p]).join(' and a ')}. `:`Better for ${other}. `)+`Fairy-Stockfish alone plays ${said(B,r.instead)}.`;
    const s=r.sit;
    if(s?.kind==='mated')note='You are being mated here, so waiting may beat moving.'+(s.piece?` A ${NAME[s.piece]} in hand would stop it.`:'');
    if(s?.kind==='losing')note='You are losing here but ahead on time, so waiting may beat moving.';
    if(s?.kind==='need')note=`A ${NAME[s.piece]} in hand would mate, so waiting for one may be better.`;
  }
  const seq=story(line.map(t=>[b,t])).map(x=>x[1]);
  tips[b]={m,text:seq[0]||said(B,r.move),then:seq.slice(1,4).join(' '),score,note,done:r.done};
  drawTip(b);drawArrow(b);drawTray(b);
}

/* ---- drawing ---- */
const pic=p=>`<svg viewBox="0 0 45 45" aria-hidden="true"><use href="#p${isW(p)?'w':'b'}${p.toLowerCase()}"/></svg>`;
const up=b=>team(b,true)===S.team;             // White at the bottom
const el=[];
for(const b of [0,1]){
  const d=document.createElement('section');d.className='bd';d.setAttribute('aria-label',SIDE[b]+' board');
  d.innerHTML='<div class="who two"></div><div class="board"></div><div class="who one"></div><div class="hint" data-side="'+SIDE[b]+' board"></div>';
  $('boards').append(d);el[b]=d;
}
const barOf=(b,w)=>el[b].children[w===up(b)?2:0];
function bar(b,w){
  const h=barOf(b,w),mine=team(b,w)===S.team;
  h.innerHTML=`<div class="top"><span class="nm">${human(b,w)?'You':mine?'Net, your partner':'Net'}<em>, ${w?'White':'Black'}</em></span><span class="ck"></span></div><div class="tray"></div>`;
}
function drawTray(b){
  const V=seen(b);
  for(const w of [true,false]){
    const t=barOf(b,w).children[1];if(!t)continue;
    t.innerHTML=[...KIND].map(p=>{const q=w?p:p.toLowerCase(),on=human(b,w),n=(on?V:G.bd[b]).hand[q];
      return `<span data-p="${p}" class="${n?'':'no'}${sel?.b===b&&sel.drop===p&&on?' sel':''}${tips[b]?.m.drop===p&&on&&n?' tip':''}">${pic(q)}${n>1?`<b>${n}</b>`:''}</span>`}).join('');
  }
}
function drawBoard(b){
  const R=G.bd[b],B=seen(b),w=up(b),L=G.last[b],hot=L?[L.from,L.to]:[],k=checked(R,R.w)?B.sq.indexOf(R.w?'K':'k'):-1,turn=myTurn(b),mine=!G.over&&mySide(b)!==null,queued=pre[b].flatMap(m=>[m.from,m.to]);
  let o='';
  for(let i=0;i<64;i++){
    const s=w?i^56:i^7,p=B.sq[s],go=sel?.b===b&&(sel.drop?{drop:sel.drop,to:s}:{from:sel.from,to:s}),can=go&&(turn?legal(B,go):canPre(B,go));
    const c=[((s>>3)+(s&7))%2?'':'d',hot.includes(s)?'hl':'',queued.includes(s)?'pm':'',s===k?'ck1':'',sel?.b===b&&sel.from===s?'sel':'',can?'to':'',can&&p?'x':'',mine&&p&&isW(p)===B.w?'own':'',drag?.b===b&&drag.from===s?'lift':''].join(' ');
    o+=`<i data-s="${s}" class="${c}">${p?pic(p):''}${i%8?'':`<u class="r">${(s>>3)+1}</u>`}${i<56?'':`<u class="f">${'abcdefgh'[s&7]}</u>`}</i>`;
  }
  const d=el[b].children[1];
  d.innerHTML=o+'<svg viewBox="0 0 8 8"></svg>';
  if(ask?.b===b){
    const q=document.createElement('div');q.className='promo';
    q.innerHTML=[...'qrbn'].map(p=>`<button data-q="${p}" aria-label="${NAME[p.toUpperCase()]}">${pic(B.w?p.toUpperCase():p)}</button>`).join('');
    d.append(q);
  }
  drawArrow(b);
}
function drawArrow(b){
  const g=el[b].querySelector('.board>svg'),t=tips[b];
  if(!g)return;
  if(!t){g.innerHTML='';return}
  const at=s=>up(b)?[(s&7)+.5,7.5-(s>>3)]:[7.5-(s&7),(s>>3)+.5],[x,y]=at(t.m.to),c='#1fa35f';
  if(t.m.drop){g.innerHTML=`<circle cx="${x}" cy="${y}" r=".44" fill="none" stroke="${c}" stroke-width=".1"/><svg x="${x-.4}" y="${y-.4}" width=".8" height=".8" viewBox="0 0 45 45" opacity=".6"><use href="#p${G.bd[b].w?'w':'b'}${t.m.drop.toLowerCase()}"/></svg>`;return}
  const [a,z]=at(t.m.from),d=Math.hypot(x-a,y-z),u=(x-a)/d,v=(y-z)/d,e=.42,hx=x-u*e,hy=y-v*e;
  g.innerHTML=`<g opacity=".85"><path d="M${a+u*.2} ${z+v*.2}L${hx} ${hy}" stroke="${c}" stroke-width=".17" stroke-linecap="round"/><path d="M${x-u*.05} ${y-v*.05}L${hx-v*.24} ${hy+u*.24}L${hx+v*.24} ${hy-u*.24}z" fill="${c}"/></g>`;
}
function drawTip(b){
  const h=el[b].children[3],t=tips[b],mine=myTurn(b);
  h.textContent='';
  const p=document.createElement('p');h.append(p);
  if(G.over)return;
  if(t){
    const s=document.createElement('b');s.textContent='Best: '+t.text;p.append(s,` (${t.score})`+(t.then?', then '+t.then:''));
    const u=document.createElement('button');u.textContent='Play it';u.dataset.play=b;p.append(u);
    const n=document.createElement('small');n.textContent=t.note||(t.done?'':'Still looking…');h.append(n);
  }else if(pre[b].length){
    p.append('Premove: '+pre[b].map(m=>(m.drop?m.drop+'@':'')+(m.drop?'':sqn(m.from)+'-')+sqn(m.to)).join(', '));
    const u=document.createElement('button');u.textContent='Cancel';u.dataset.unpre=b;p.append(u);
  }else if(mine&&stuck(G.bd[b]))p.textContent='No legal move here. You have to wait for a piece.';
  else if(mine)p.textContent='Your move'+(S.hint?'. Looking for the best one…':'');
  else p.textContent=sits[b]?'The net is sitting: it chose to wait.':G.state==='run'?(stuck(G.bd[b])?'The net has no legal move and must wait.':'The net is thinking…'):'The net is to move.';
}
const mmss=t=>{t=Math.max(0,t);if(t<1e4)return (Math.floor(t/100)/10).toFixed(1);t=Math.ceil(t/1000);return Math.floor(t/60)+':'+String(t%60).padStart(2,'0')};
function drawClocks(){
  for(const b of [0,1])for(const k of [0,1]){
    const c=barOf(b,!k).querySelector('.ck'),t=left(b,k),on=!G.over&&(G.bd[b].w?0:1)===k;
    const s=S.clocks?mmss(t):on?'to move':'';
    if(c.textContent!==s)c.textContent=s;
    c.className='ck'+(on?' run':'')+(S.clocks&&t<1e4?' low':'');c.hidden=!s;
  }
}
function drawThink(){
  const p=win==null?50:Math.round(win*100);
  $('wb').style.width=p+'%';$('wn').textContent=win==null?'':`Net ${p}%`;$('wy').textContent=win==null?'No moves yet':`You ${100-p}%`;
  $('think').innerHTML=[0,1].map(b=>{const v=views[b];if(!v)return '';
    return `<section class="th"><h3>${SIDE[b]} board${v.pal?', as your partner':''}: ${v.move}</h3>${v.top.map(x=>`<div><s style="width:${x.share*100}%"></s><span>${x.t}</span><span>${Math.round(x.share*100)}%</span></div>`).join('')}<p>${v.looks} looks${v.ms?` in ${(v.ms/1000).toFixed(1)} s`:''}${v.line.length?'. Expects '+v.line.map(([c,t])=>t+(c===b?'':` (${SIDE[c].toLowerCase()})`)).join(', '):''}</p></section>`}).join('');
}
function drawLog(){
  $('log').innerHTML=G.log.map(m=>`<div class="${team(m.b,!m.k)===S.team?'':'n'}"><span>${SIDE[m.b]}</span><span>${m.text}</span><span>${S.clocks?mmss(m.clk):''}</span><span>${m.win==null?'':Math.round(m.win*100)+'%'}</span></div>`).join('');
  $('log').scrollTop=1e6;
}
function draw(){
  for(const b of [0,1]){
    bar(b,true);bar(b,false);drawTray(b);drawBoard(b);drawTip(b);
    el[b].className='bd'+(b===focus?'':' mini')+(!G.over&&mySide(b)!==null?' mine':'')+(myTurn(b)?' turn':'');
  }
  drawClocks();drawThink();drawLog();
  const o=G.over,g=$('go');
  g.disabled=!ready;
  g.textContent=!ready?'Loading':o?'Play again':{ready:'Start game',run:'Pause',pause:'Go on'}[G.state];
  $('back').disabled=!G.back.some(x=>x.who==='you');$('more').disabled=!S.clocks||!!o;
  if(!ready)return;
  $('msg').textContent=o?(o.loser<0?'No one can move on either board. The match is drawn.':`${o.how==='mate'?'Checkmate':'Time ran out'} on the ${SIDE[o.b].toLowerCase()} board. ${o.loser===S.team?'The net wins.':'You win!'}`)
    :G.state==='ready'?'Press Start or make a move to begin.':G.state==='pause'?'Paused. Making a move also starts the clocks again.':'';
}
setInterval(()=>{
  if(G?.state!=='run')return;
  if(S.clocks)for(const b of [0,1]){const k=G.bd[b].w?0:1;if(left(b,k)<=0){const l=team(b,!k);end(l,'time',b);G.clk[b][k]=0;draw();return}}
  drawClocks();
},100);

/* ---- playing with mouse or finger ---- */
function dropDrag(){drag?.ghost?.remove();drag=null}
function attempt(b,to){
  if(!sel||sel.b!==b||G.over)return false;
  const m=sel.drop?{drop:sel.drop,to}:{from:sel.from,to};
  if(!myTurn(b)){
    const V=seen(b);
    if(!canPre(V,m))return false;
    if(promotes(V,m))m.promo='q';
    pre[b].push(m);sel=null;draw();return true;
  }
  if(!legal(G.bd[b],m))return false;
  if(promotes(G.bd[b],m)){ask={b,m};sel=null;drawBoard(b);return true}
  mine(b,m);return true;
}
function mine(b,m){
  if(!ready)return;
  if(G.state!=='run')run();
  sel=null;move(b,m,'you');
}
function pick(b,s){const o=sel?.b;sel=s;for(const x of new Set([o,b]))if(x!=null){drawBoard(x);drawTray(x)}}
$('boards').addEventListener('pointerdown',e=>{
  const sec=e.target.closest('.bd');if(!sec||e.button)return;
  const b=el.indexOf(sec);
  if(sec.classList.contains('mini')&&matchMedia('(max-width:699px)').matches){if(e.target.closest('button'))return;focus=b;sel=null;e.preventDefault();draw();return}
  if(mySide(b)===null||G.over||!ready||e.target.closest('button:not([data-q])'))return;
  const q=e.target.closest('[data-q]');
  if(q){const a=ask;ask=null;mine(b,{...a.m,promo:q.dataset.q});return}
  if(ask){ask=null;drawBoard(b);return}
  const B=seen(b),sp=e.target.closest('.tray span'),i=e.target.closest('.board i');
  let s=null;
  if(sp){
    if(!sp.closest('.one')||!B.hand[B.w?sp.dataset.p:sp.dataset.p.toLowerCase()])return;
    if(sel?.b===b&&sel.drop===sp.dataset.p){pick(b,null);return}
    s={b,drop:sp.dataset.p};
  }else if(i){
    const z=+i.dataset.s;
    if(attempt(b,z))return;
    if(sel?.b===b&&sel.from===z){pick(b,null);return}
    if(B.sq[z]&&isW(B.sq[z])===B.w)s={b,from:z};else{if(!sel&&pre[b].length)unPre(b);else pick(b,null);return}
  }else return;
  e.preventDefault();
  try{sec.setPointerCapture(e.pointerId)}catch{}        // the squares are redrawn, the board's frame is not
  dropDrag();drag={...s,id:e.pointerId,x:e.clientX,y:e.clientY};
  pick(b,s);
});
addEventListener('pointermove',e=>{
  if(!drag||e.pointerId!==drag.id)return;
  if(!drag.ghost){
    if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<6)return;
    const B=seen(drag.b),g=document.createElement('div'),c=el[drag.b].children[1].clientWidth/8*1.25,p=drag.drop||B.sq[drag.from];
    g.id='ghost';g.style.width=g.style.height=c+'px';g.innerHTML=pic(drag.drop&&!B.w?p.toLowerCase():p);
    document.body.append(g);drag.ghost=g;
  }
  drag.ghost.style.left=e.clientX+'px';drag.ghost.style.top=e.clientY+'px';
});
addEventListener('pointerup',e=>{
  if(!drag||e.pointerId!==drag.id)return;
  const d=drag,moved=!!d.ghost;dropDrag();
  if(moved){
    const i=document.elementFromPoint(e.clientX,e.clientY)?.closest?.('.board i');
    if(!(i&&el.indexOf(i.closest('.bd'))===d.b&&attempt(d.b,+i.dataset.s)))pick(d.b,null);
  }else drawBoard(d.b);
});
addEventListener('pointercancel',()=>{if(drag){const b=drag.b;dropDrag();pick(b,null)}});
$('boards').addEventListener('contextmenu',e=>{const s=e.target.closest('.bd'),b=el.indexOf(s);if(s&&(pre[b].length||sel?.b===b)){e.preventDefault();unPre(b)}});
addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('dlg').open)for(const b of [0,1])if(pre[b].length||sel?.b===b)unPre(b)});
$('boards').addEventListener('click',e=>{const c=e.target.closest('[data-unpre]');if(c){unPre(+c.dataset.unpre);return}const p=e.target.closest('[data-play]');if(p){const b=+p.dataset.play;if(tips[b])mine(b,tips[b].m)}});

/* ---- buttons ---- */
$('go').onclick=()=>{
  if(G.over){fresh();hints();run()}
  else if(G.state==='run'){freeze();draw()}else run();
};
$('back').onclick=takeBack;
$('more').onclick=()=>{for(const b of [0,1])G.clk[b][team(b,true)===S.team?0:1]+=60000;drawClocks()};
$('hon').checked=S.hint;$('hsrc').value=S.src;
$('hon').onchange=e=>{S.hint=e.target.checked;keep();hints();draw()};
$('hsrc').onchange=e=>{S.src=e.target.value;S.hint=$('hon').checked=true;keep();hints();draw()};
const FORM=['seats','team','clocks','mine','nets','inc','pace','sit'];
const timed=()=>document.querySelectorAll('.tm').forEach(x=>x.hidden=!$('clocks').value);
$('clocks').onchange=timed;
$('new').onclick=()=>{
  if(G.state==='run'){freeze();draw()}
  for(const f of FORM)$(f).value=typeof S[f]==='boolean'?(S[f]?'1':''):S[f];
  timed();$('dlg').returnValue='';$('dlg').showModal();
};
$('frm').onsubmit=e=>{
  e.preventDefault();
  if(e.submitter?.value==='no'){$('dlg').close();return}
  for(const f of FORM){const v=$(f).value;S[f]=typeof DEF[f]==='boolean'?!!v:typeof DEF[f]==='number'?+v:v}
  S.mine=S.mine>0?S.mine:DEF.mine;S.nets=S.nets>0?S.nets:DEF.nets;S.inc=Math.max(0,S.inc||0);
  keep();$('dlg').close();freeze();fresh();hints();draw();run();
};
function bpgn(){
  const n=(b,w)=>human(b,w)?'You':'Net',o=G.over,res=!o?'*':o.loser<0?'1/2-1/2':o.loser===1?'1-0':'0-1';
  const t=[['Event','Playing the bughouse net'],['WhiteA',n(0,true)],['BlackA',n(0,false)],['WhiteB',n(1,true)],['BlackB',n(1,false)],['TimeControl',S.clocks?`${Math.round(Math.max(S.mine,S.nets)*60)}+${S.inc}`:'-'],['Result',res]];
  if(S.clocks&&S.mine!==S.nets)t.push(['Clocks',[0,1].flatMap(b=>[true,false].map(w=>60*(team(b,w)===S.team?S.mine:S.nets))).join(' ')]);
  return t.map(([k,v])=>`[${k} "${v}"]`).join('\n')+'\n\n'+G.log.map(m=>`${m.label}. ${m.text}${S.clocks?` {${(m.clk/1000).toFixed(1)}}`:''}`).join(' ')+' '+res+'\n';
}
$('copy').onclick=async e=>{
  const b=e.target;let ok=true;
  try{await navigator.clipboard.writeText(bpgn())}catch{ok=false}
  b.textContent=ok?'Copied':'Copying was refused';setTimeout(()=>b.textContent='Copy the game',1800);
};
document.addEventListener('visibilitychange',()=>{if(document.hidden&&G?.state==='run'&&S.clocks){freeze();draw()}});

/* ---- loading ---- */
const TEXT=['onemind.js','net-worker.js','rules.js','fairy.js','bot.js','fairy-worker.js'],BIN=['onemind.wasm','net.txt','fairy.wasm'];
async function grab(f){
  const r=await fetch(f);if(!r.ok)throw Error(`${f} did not load (${r.status}).`);
  if(TEXT.includes(f)){files[f]=await r.text();return}
  const parts=[],rd=r.body.getReader();let n=0;
  for(;;){const {done,value}=await rd.read();if(done)break;parts.push(value);n+=value.length;if(f==='net.txt')$('msg').textContent=`Loading the net: ${(n/1e6).toFixed(1)} MB`}
  const a=new Uint8Array(n);let o=0;for(const p of parts){a.set(p,o);o+=p.length}
  if(f==='net.txt'){const t=atob(new TextDecoder().decode(a)),u=new Uint8Array(t.length);for(let i=0;i<t.length;i++)u[i]=t.charCodeAt(i);files[f]=u.buffer}
  else files[f]=a.buffer;
}
async function boot(old){
  if(old?.G){S={...S,...old.S};G=old.G;G.state=G.over?'over':G.state==='ready'?'ready':'pause';focus=old.focus}else fresh();
  if(S.seats!=='both')focus=+S.seats;
  draw();
  try{
    await Promise.all([...TEXT,...BIN].map(grab));
    $('msg').textContent='Starting the net…';
    for(const b of [0,1])nets[b]=worker('net',r=>fromNet(b,r));
    await Promise.all(nets.map(w=>w.up));
    ready=true;hints();draw();
  }catch(e){$('go').textContent='Not loaded';$('msg').textContent='The net could not start on this device. '+e.message}
}
const hot=window.claude?.hot;
hot?.snapshot(()=>({S,focus,G:{...G,back:G.back.slice(-20),clk:allClocks()}}));
if(hot?.ready)hot.ready(boot);else boot(hot?.data);
window.__play={get G(){return G},get S(){return S},get views(){return views},get tips(){return tips},get pre(){return pre},bpgn,mine};      // for play/test
}
