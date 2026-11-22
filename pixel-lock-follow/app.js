'use strict';

const el = id => document.getElementById(id);
const view = el('view'), overview = el('overview');
const credit = el('credit').innerHTML;
let state, image, token, playing = false, timer = 0, generation = 0, transportVersion = 0;
let requests = Promise.resolve(), held = null, repeat = 0;
const directions = {ArrowUp:[0,-1], ArrowDown:[0,1], ArrowLeft:[-1,0], ArrowRight:[1,0]};

function running(value) {
  transportVersion++;
  playing = value;
  clearTimeout(timer);
  el('play').textContent = playing ? 'Pause' : 'Play';
}

function render() {
  if (!state || !image) return;
  const [w,h] = state.view, [x,y] = state.origin;
  const ctx = view.getContext('2d');
  ctx.setTransform(view.width/w,0,0,view.height/h,0,0);
  ctx.fillStyle = '#17231e'; ctx.fillRect(0,0,w,h);
  ctx.drawImage(image,-x,-y);
  const half = Number(el('size').value)/2;
  ctx.strokeStyle='rgba(0,0,0,.72)'; ctx.lineWidth=2;
  ctx.strokeRect(w/2-half,h/2-half,2*half,2*half);
  ctx.strokeStyle='rgba(255,255,255,.85)'; ctx.lineWidth=1; ctx.setLineDash([4,4]);
  ctx.strokeRect(w/2-half,h/2-half,2*half,2*half); ctx.setLineDash([]);
  if (state.point) {
    const r = state.size/2;
    ctx.strokeStyle = state.mode==='Following' ? '#85ffd0' : '#ffbb6b';
    ctx.lineWidth=2; ctx.strokeRect(state.point[0]-x-r,state.point[1]-y-r,2*r,2*r);
  }
  ctx.strokeStyle='#fff'; ctx.lineWidth=1.25;
  ctx.beginPath();
  for (const [a,b] of [[1,0],[-1,0],[0,1],[0,-1]]) {
    ctx.moveTo(w/2+a*3,h/2+b*3); ctx.lineTo(w/2+a*9,h/2+b*9);
  }
  ctx.stroke();
  const mapHeight = Math.max(1,Math.round(overview.width*state.source[1]/state.source[0]));
  if (overview.height!==mapHeight) overview.height=mapHeight;
  const map = overview.getContext('2d');
  map.setTransform(overview.width/state.source[0],0,0,overview.height/state.source[1],0,0);
  map.drawImage(image,0,0);
  map.lineWidth=4; map.strokeStyle='#17241c'; map.strokeRect(x,y,w,h);
  map.lineWidth=2; map.strokeStyle='#edfff0'; map.strokeRect(x,y,w,h);
  el('mode').dataset.mode = el('mode').textContent = state.mode;
  let message = state.message;
  if (state.mode==='Acquiring') message += ' '+Math.round(100*state.progress)+'%';
  if (state.ended) message = 'End of clip. Replay to try another selection.';
  if (el('message').textContent !== message) el('message').textContent = message;
  const active = ['Following','Acquiring','Holding'].includes(state.mode);
  el('lock').textContent = active ? 'Unlock' : 'Lock-follow';
  el('lock').disabled = state.ended;
  el('lock').setAttribute('aria-pressed',String(active));
  el('size').disabled = active;
  el('play').disabled = state.ended;
  el('timeline').max = Math.max(1,state.count-1);
  el('timeline').value = state.frame;
  el('time').textContent = (state.frame/state.fps).toFixed(1)+' / '+((state.count-1)/state.fps).toFixed(1)+' s';
}

// Serialize frame advances and controls. A lock carries the frame number that was
// actually displayed at the instant of the click, including during playback.
function send(action, fields={}) {
  const epoch = generation;
  const job = requests.then(async () => {
    if (epoch!==generation) return false;
    const response = await fetch('/trial', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({id:token,action,...fields}), signal:AbortSignal.timeout(8000)});
    if (!response.ok) {
      const error = await response.json().catch(()=>({}));
      throw new Error(error.error || 'Replay request failed.');
    }
    const next = JSON.parse(response.headers.get('X-Trial'));
    const blob = await response.blob();
    const bitmap = await createImageBitmap(blob);
    if (epoch!==generation) {bitmap.close();return false;}
    image?.close(); image=bitmap; state=next; token=next.id;
    if (state.ended) running(false);
    render();
    return true;
  });
  requests = job.catch(error => {
    if (epoch===generation) {
      running(false); clearSteer();
      el('message').textContent = error.message+' Use Replay to restart if needed.';
    }
    return false;
  });
  return requests;
}

async function tick() {
  if (!playing || !state) return;
  const epoch=generation, version=transportVersion, started=performance.now();
  await send('step',{frame:state.frame,direction:held ? directions[held] : [0,0]});
  if (epoch===generation && version===transportVersion && playing) {
    timer=setTimeout(tick, Math.max(0,1000/state.fps-(performance.now()-started)));
  }
}
function play() {
  if (playing || !state || state.ended) return;
  running(true); timer=setTimeout(tick,0);
}
function replay() {
  running(false); clearSteer(); generation++;
  el('play').disabled = el('lock').disabled = true;
  if (el('clip').value==='duck') el('credit').innerHTML=credit;
  else el('credit').textContent=el('clip').value==='puck' ? 'Generated footage · moving puck and fixed cover' : 'Local recording';
  return send('open',{clip:el('clip').value});
}
async function lock() {
  if (!state || state.ended || el('lock').disabled) return;
  const active = ['Following','Acquiring','Holding'].includes(state.mode);
  el('lock').disabled=true;
  const ok = await send(active?'unlock':'lock',{frame:state.frame,size:Number(el('size').value)});
  if (ok && !active && state.mode==='Acquiring') play();
}

function clearSteer() {held=null; clearTimeout(repeat);}
function steer(key) {
  clearSteer(); held=key;
  async function nudge() {
    if (key!==held || !state) return;
    if (!playing) {
      const [dx,dy]=directions[key];
      await send('aim',{point:[state.aim[0]+dx*10,state.aim[1]+dy*10]});
    }
    if (key===held) repeat=setTimeout(nudge,65);
  }
  nudge();
}
el('lock').onclick=lock;
el('replay').onclick=replay;
el('clip').onchange=replay;
el('play').onclick=()=>playing ? running(false) : play();
el('size').onchange=render;
for (const canvas of [view,overview]) {
  canvas.onclick=event=>{
    if (!state) return;
    const rect=canvas.getBoundingClientRect();
    const u=(event.clientX-rect.left)/rect.width, v=(event.clientY-rect.top)/rect.height;
    const point=canvas===view ? [state.origin[0]+u*state.view[0],state.origin[1]+v*state.view[1]]
                              : [u*state.source[0],v*state.source[1]];
    send('aim',{point});
  };
}
for (const btn of document.querySelectorAll('[data-key]')) {
  btn.onpointerdown=e=>{
    if (e.button!==0 || !e.isPrimary) return;
    e.preventDefault();btn.setPointerCapture(e.pointerId);steer(btn.dataset.key);
  };
  btn.onlostpointercapture=clearSteer;
  btn.onclick=e=>{if (e.detail===0) {steer(btn.dataset.key);clearSteer();}};
}
addEventListener('keydown',e=>{
  if (e.target.tagName==='SELECT' || !directions[e.key]) return;
  e.preventDefault(); if (!e.repeat) steer(e.key);
});
addEventListener('keyup',e=>{if (e.key===held) clearSteer();});
addEventListener('blur',clearSteer);
document.addEventListener('visibilitychange',()=>{if (document.hidden) {running(false);clearSteer();}});
addEventListener('pagehide',()=>{
  if (token) navigator.sendBeacon('/trial',new Blob([JSON.stringify({id:token,action:'close'})],{type:'application/json'}));
});
async function init() {
  try {
    const response = await fetch('/clips');
    el('live-link').hidden = response.headers.get('X-Live-Camera') !== '1';
    const clips = await response.json();
    el('clip').replaceChildren(...clips.map(c=>new Option(c.title,c.id)));
  } finally {
    replay();
  }
}
init().catch(()=>{}); // The built-in clip options also work when the catalogue is unavailable.
