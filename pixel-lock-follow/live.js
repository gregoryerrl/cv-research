'use strict';

const el = id => document.getElementById(id);
const canvas = el('live-view'), ctx = canvas.getContext('2d');
const directions = {ArrowUp:[0,-1], ArrowDown:[0,1], ArrowLeft:[-1,0], ArrowRight:[1,0]};
let token = null, state = null, bitmap = null, generation = 0, timer;
let held = null, tap = null, pending = null, controlBusy = false;
let display = null, lastDraw = 0, rateStart = 0, rateFrames = 0;

function status(mode, message) {
  el('mode').textContent = el('mode').dataset.mode = mode;
  if (el('message').textContent !== message) el('message').textContent = message;
}
function draw() {
  if (!bitmap || !state) return;
  ctx.drawImage(bitmap,0,0);
  const x=canvas.width/2, y=canvas.height/2, r=Number(el('size').value)/2;
  ctx.strokeStyle='#18251c'; ctx.lineWidth=3; ctx.strokeRect(x-r,y-r,2*r,2*r);
  ctx.strokeStyle='#fff'; ctx.lineWidth=1; ctx.setLineDash([4,4]);
  ctx.strokeRect(x-r,y-r,2*r,2*r); ctx.setLineDash([]);
  if (state.point) {
    const half=state.size/2;
    ctx.lineWidth=2; ctx.strokeStyle=state.mode==='Following' ? '#85ffd0' : '#ffbb6b';
    ctx.strokeRect(state.point[0]-half,state.point[1]-half,state.size,state.size);
  }
  ctx.strokeStyle='#fff'; ctx.lineWidth=1.5; ctx.beginPath();
  for (const [a,b] of [[1,0],[-1,0],[0,1],[0,-1]]) {
    ctx.moveTo(x+a*3,y+b*3); ctx.lineTo(x+a*9,y+b*9);
  }
  ctx.stroke();
}
function render() {
  draw();
  const active=['Acquiring','Following','Holding'].includes(state.mode);
  let message=state.message;
  if (state.mode==='Acquiring') message+=' '+Math.round(state.progress*100)+'%';
  status(state.mode,message);
  el('lock').disabled=controlBusy; el('lock').textContent=active?'Unlock':'Lock-follow';
  el('lock').setAttribute('aria-pressed',String(active)); el('size').disabled=active;
  el('connect').textContent='Disconnect'; el('connect').disabled=false;
  el('pose').textContent='Pan '+state.pose[0]+' µs · Tilt '+state.pose[1]+' µs';
}
function release(id) {
  if (!id) return;
  const body=new Blob([JSON.stringify({action:'close',id})],{type:'application/json'});
  navigator.sendBeacon('/live/trial',body);
}
function disconnect(message='Camera released.') {
  generation++; clearTimeout(timer); release(token);
  token=state=pending=held=tap=null; controlBusy=false;
  display=null; lastDraw=rateStart=rateFrames=0; el('preview-rate').textContent='';
  bitmap?.close(); bitmap=null; ctx.clearRect(0,0,canvas.width,canvas.height);
  el('connect').disabled=false; el('connect').textContent='Connect camera';
  el('lock').disabled=true; el('lock').textContent='Lock-follow'; el('lock').setAttribute('aria-pressed','false');
  el('size').disabled=false; el('pose').textContent=''; status('Offline',message);
}
function recordDisplay(frame, start, received) {
  if (display?.frame===frame) return;
  const drawn=performance.now();
  display={frame,interval:lastDraw ? drawn-lastDraw : 0,fetch:received-start,draw:drawn-received};
  lastDraw=drawn;
  if (!rateStart) {rateStart=drawn; return;}
  rateFrames++;
  if (drawn-rateStart<1000) return;
  el('preview-rate').textContent=(1000*rateFrames/(drawn-rateStart)).toFixed(1)+' fps · ';
  rateFrames=0; rateStart=drawn;
}
async function update(epoch, command) {
  try {
    const start=performance.now();
    const response=await fetch('/live/trial',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({id:token,...command,display}),signal:AbortSignal.timeout(5500)});
    if (!response.ok) throw Object.assign(new Error((await response.json()).error),{status:response.status});
    const next=JSON.parse(response.headers.get('X-Trial'));
    if (epoch!==generation) {if (command.action==='open') release(next.id); return;}
    token=next.id;
    const blob=await response.blob();
    const received=performance.now();
    const img=await createImageBitmap(blob);
    if (epoch!==generation) {img.close();return;}
    bitmap?.close(); bitmap=img; state=next;
    if (['lock','unlock'].includes(command.action)) controlBusy=false;
    render();
    recordDisplay(next.frame,start,received);
  } catch(error) {
    if (epoch!==generation) return;
    if (error.status===400 && command.action==='lock') {
      controlBusy=false; el('lock').disabled=false; status('Manual',error.message);
    } else {
      disconnect(error.message || 'Connection interrupted. Reconnect to the camera.'); return;
    }
  }
  timer=setTimeout(()=>tick(epoch),0);
}
function tick(epoch) {
  if (epoch!==generation || !token) return;
  let command=pending; pending=null;
  if (!command) {
    const key=held || tap; tap=null;
    command={action:'step',frame:state.frame,direction:directions[key] || [0,0],profile:el('response').value};
  }
  update(epoch,command);
}
function connect() {
  if (token) {disconnect();return;}
  el('connect').disabled=true; status('Connecting','Opening the camera and mount…');
  update(++generation,{action:'open'});
}
el('connect').onclick=connect;
el('lock').onclick=()=>{
  if (!state || controlBusy) return;
  controlBusy=true;el('lock').disabled=true;
  const active=['Acquiring','Following','Holding'].includes(state.mode);
  pending={action:active?'unlock':'lock',frame:state.frame,size:Number(el('size').value)};
};
el('size').onchange=draw;
function press(key) {if (token) {held=key; tap=key;}}
function lift(key) {if (held===key) held=null;}
for (const button of document.querySelectorAll('[data-key]')) {
  button.onpointerdown=e=>{
    if (!e.isPrimary || e.button!==0) return;
    e.preventDefault();button.setPointerCapture(e.pointerId);press(button.dataset.key);
  };
  button.onlostpointercapture=()=>lift(button.dataset.key);
  button.onclick=e=>{if (e.detail===0 && token) tap=button.dataset.key;};
}
addEventListener('keydown',e=>{
  if (e.key in directions && e.target.tagName!=='SELECT') {
    e.preventDefault(); if (!e.repeat) press(e.key);
  }
});
addEventListener('keyup',e=>lift(e.key));
addEventListener('blur',()=>{held=tap=null;});
document.addEventListener('visibilitychange',()=>{if (document.hidden) disconnect();});
addEventListener('pagehide',()=>disconnect());
if (!document.hidden) connect();
