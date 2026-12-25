/* Rules of one bughouse board. The same code as the game viewer (viewer/template.html). */
const START='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const isW=p=>p<'a', sqn=s=>'abcdefgh'[s&7]+((s>>3)+1), num=n=>n.charCodeAt(0)-97+8*(n[1]-1);
function setup(fen){
  const b={sq:Array(64).fill(''),pro:{},hand:{},w:true,castle:'',ep:-1,ply:0};
  for(const p of 'PNBRQpnbrq')b.hand[p]=0;
  let [pl,...rest]=fen.trim().split(/\s+/),h=pl.match(/\[([^\]]*)\]/);
  if(h){pl=pl.slice(0,h.index);for(const c of h[1])if(c in b.hand)b.hand[c]++}
  const rows=pl.split('/');
  if(rows.length===9)for(const c of rows.pop())if(c in b.hand)b.hand[c]++;
  if(rows.length!==8)throw Error('The starting position in the text could not be read.');
  rows.forEach((row,r)=>{let f=0;for(const c of row){const s=(7-r)*8+f;if(c==='~')b.pro[s-1]=1;else if(c>='1'&&c<='8')f+=+c;else{b.sq[s]=c;f++}}});
  b.w=(rest[0]||'w')==='w';b.castle=rest[1]&&rest[1]!=='-'?rest[1]:'';b.ep=/^[a-h][36]$/.test(rest[2]||'')?num(rest[2]):-1;
  b.ply=2*((+rest[4]||1)-1)+(b.w?0:1);
  return b;
}
const copy=b=>({sq:b.sq.slice(),pro:{...b.pro},hand:{...b.hand},w:b.w,castle:b.castle,ep:b.ep,ply:b.ply});
function clear(b,a,z){                       // nothing between a and z on a line
  const df=Math.sign((z&7)-(a&7)),dr=Math.sign((z>>3)-(a>>3));
  for(let s=a+df+8*dr;s!==z;s+=df+8*dr)if(b.sq[s])return false;
  return true;
}
function hits(b,a,z){                        // the piece on a attacks z
  const p=b.sq[a].toLowerCase(),df=Math.abs((z&7)-(a&7)),dr=(z>>3)-(a>>3),ar=Math.abs(dr);
  if(a===z)return false;
  if(p==='p')return df===1&&dr===(isW(b.sq[a])?1:-1);
  if(p==='n')return df*ar===2;
  if(p==='k')return df<2&&ar<2;
  const st=!df||!ar,di=df===ar;
  return (p==='q'?st||di:p==='r'?st:di)&&clear(b,a,z);
}
const attacked=(b,z,byW)=>b.sq.some((p,a)=>p&&isW(p)===byW&&hits(b,a,z));
const checked=(b,w)=>{const k=b.sq.indexOf(w?'K':'k');return k>=0&&attacked(b,k,!w)};
function reach(b,a,z){                       // could a-z be a move, own king's safety aside
  const p=b.sq[a],q=b.sq[z];
  if(!p||isW(p)!==b.w||q&&isW(q)===b.w)return false;
  const d=b.w?8:-8;
  if(p==='P'||p==='p'){
    if(hits(b,a,z))return !!q||z===b.ep;
    return !q&&(z===a+d||z===a+2*d&&!b.sq[a+d]&&(a>>3)===(b.w?1:6));
  }
  if(p.toLowerCase()==='k'&&Math.abs(z-a)===2&&(a===4||a===60)&&(a>>3)===(b.w?0:7)){
    const short=z>a,c=short?'k':'q',r=short?a+3:a-4;
    return b.castle.includes(b.w?c.toUpperCase():c)&&b.sq[r].toLowerCase()==='r'&&clear(b,a,r)&&!attacked(b,a,!b.w)&&!attacked(b,(a+z)/2,!b.w);
  }
  return hits(b,a,z);
}
function play(b,m){                          // changes b, returns the captured piece as it lands in a pocket
  let cap='';
  if(m.drop){const p=b.w?m.drop:m.drop.toLowerCase();b.sq[m.to]=p;b.hand[p]=Math.max(0,b.hand[p]-1);b.ep=-1}
  else{
    const p=b.sq[m.from],k=p.toLowerCase(),z=m.to,a=m.from;
    let at=z;
    if(k==='p'&&z===b.ep&&(a&7)!==(z&7)&&!b.sq[z])at=z+(b.w?-8:8);
    if(b.sq[at]){cap=b.pro[at]?(isW(b.sq[at])?'P':'p'):b.sq[at];b.sq[at]='';delete b.pro[at]}
    b.sq[a]='';b.sq[z]=p;
    if(b.pro[a]){delete b.pro[a];b.pro[z]=1}
    if(k==='p'&&(z>>3)%7===0){const q=m.promo||'q';b.sq[z]=b.w?q.toUpperCase():q;b.pro[z]=1}
    if(k==='k'&&Math.abs(z-a)===2){const r=z>a?a+3:a-4;b.sq[(a+z)/2]=b.sq[r];b.sq[r]=''}
    b.ep=k==='p'&&Math.abs(z-a)===16?(a+z)/2:-1;
    for(const [s,c] of [[4,'KQ'],[60,'kq'],[0,'Q'],[7,'K'],[56,'q'],[63,'k']])if(a===s||z===s)for(const x of c)b.castle=b.castle.replace(x,'');
  }
  b.w=!b.w;b.ply++;
  return cap;
}
const safe=(b,m)=>{const c=copy(b);play(c,m);return !checked(c,b.w)};
function legal(b,m){
  if(m.drop)return !b.sq[m.to]&&!(m.drop==='P'&&(m.to>>3)%7===0)&&safe(b,m);
  return reach(b,m.from,m.to)&&safe(b,m);
}
function stuck(b){                           // no legal move with what is in hand now
  for(let z=0;z<64;z++){
    for(const p of 'PNBRQ')if(b.hand[b.w?p:p.toLowerCase()]&&legal(b,{drop:p,to:z}))return false;
    for(let a=0;a<64;a++)if(b.sq[a]&&legal(b,{from:a,to:z}))return false;
  }
  return true;
}
function san(b,m){
  let s;
  if(m.drop)s=m.drop+'@'+sqn(m.to);
  else{
    const p=b.sq[m.from].toUpperCase(),x=b.sq[m.to]||p==='P'&&(m.from&7)!==(m.to&7)?'x':'';
    if(p==='K'&&Math.abs(m.to-m.from)===2)s=m.to>m.from?'O-O':'O-O-O';
    else if(p==='P')s=(x?'abcdefgh'[m.from&7]+'x':'')+sqn(m.to)+((m.to>>3)%7?'':'='+(m.promo||'q').toUpperCase());
    else{
      const o=b.sq.map((q,a)=>a).filter(a=>a!==m.from&&b.sq[a]===b.sq[m.from]&&legal(b,{from:a,to:m.to}));
      const f=sqn(m.from),d=!o.length?'':o.every(a=>(a&7)!==(m.from&7))?f[0]:o.every(a=>(a>>3)!==(m.from>>3))?f[1]:f;
      s=p+d+x+sqn(m.to);
    }
  }
  const c=copy(b);play(c,m);
  return s+(checked(c,c.w)?stuck(c)?'#':'+':'');
}

/* ---- for playing ---- */
function fen(b){
  let o='';
  for(let r=7;r>=0;r--){
    let e=0;
    for(let f=0;f<8;f++){const s=r*8+f,p=b.sq[s];if(!p){e++;continue}if(e){o+=e;e=0}o+=p+(b.pro[s]?'~':'')}
    o+=(e||'')+(r?'/':'');
  }
  const h=[...'QRBNPqrbnp'].map(p=>p.repeat(b.hand[p])).join(''),d=b.w?-8:8,me=b.w?'P':'p',f=b.ep&7;
  const ep=b.ep>=0&&(f>0&&b.sq[b.ep+d-1]===me||f<7&&b.sq[b.ep+d+1]===me);
  return `${o}[${h}] ${b.w?'w':'b'} ${b.castle||'-'} ${ep?sqn(b.ep):'-'} 0 ${(b.ply>>1)+1}`;
}
const uci=(b,m)=>m.drop?m.drop+'@'+sqn(m.to):sqn(m.from)+sqn(m.to)+(m.promo||'');
const fromUci=t=>t[1]==='@'?{drop:t[0].toUpperCase(),to:num(t.slice(2,4))}:{from:num(t.slice(0,2)),to:num(t.slice(2,4)),promo:t[4]};
const promotes=(b,m)=>!m.drop&&b.sq[m.from].toLowerCase()==='p'&&(m.to>>3)%7===0;
if(typeof module==='object')module.exports={START,setup,copy,legal,play,san,stuck,checked,fen,uci,fromUci,promotes,isW,sqn,num};
