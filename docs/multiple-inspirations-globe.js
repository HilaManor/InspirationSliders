/* Spherical route and camera math shared with the approved journey viewer. No runtime dependencies. */
const RAD = Math.PI / 180;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const norm = a => { const length = Math.hypot(...a); return a.map(v => v / length); };
export function vector({lat, lon}) {
  return [Math.cos(lat*RAD)*Math.cos(lon*RAD), Math.sin(lat*RAD), Math.cos(lat*RAD)*Math.sin(lon*RAD)];
}
export function coordinates(v) {
  return {lat: Math.asin(clamp(v[1], -1, 1))/RAD, lon: Math.atan2(v[2], v[0])/RAD};
}
export function slerp(a, b, fraction) {
  const t = clamp(fraction), d = clamp(dot(a,b), -1, 1);
  if (d > .999999) return norm(a.map((value,i) => value*(1-t)+b[i]*t));
  if (d < -.999999) {
    const axis = norm(cross(a, Math.abs(a[1]) < .9 ? [0,1,0] : [1,0,0]));
    return a.map((v,i) => v*Math.cos(Math.PI*t)+axis[i]*Math.sin(Math.PI*t));
  }
  const angle = Math.acos(d), denominator = Math.sin(angle);
  return a.map((value,i) => (value*Math.sin((1-t)*angle)+b[i]*Math.sin(t*angle))/denominator);
}
export function routePosition(journey, leg, alpha) {
  const [a,b,c] = journey.landmarks.map(vector);
  // Image alphas retain their original values; each displayed leg completes its geographic flight.
  const stop = leg < 2 ? journey.alpha1 : journey.alpha2;
  const progress = stop > 0 ? clamp(alpha / stop) : 0;
  return leg < 2 ? slerp(a,b,leg ? progress : 0) : slerp(b,c,progress);
}
export function stateAt(journey, seconds) {
  const keys = journey.keyframes, time = clamp(seconds, 0, journey.duration);
  let i = 0;
  while (i+1 < keys.length && keys[i+1].time <= time) i++;
  const left = keys[i], right = keys[i+1];
  let alpha = left.alpha;
  if (right && right.leg === left.leg && right.time > left.time) {
    alpha += (right.alpha-left.alpha)*clamp((time-left.time)/(right.time-left.time));
  }
  return {leg:left.leg, alpha, position:routePosition(journey,left.leg,alpha)};
}
export function cameraAt(position) {
  const c = coordinates(position), lon = c.lon*RAD, lat = c.lat*RAD;
  return {front:position, east:[-Math.sin(lon),0,Math.cos(lon)],
    north:[-Math.sin(lat)*Math.cos(lon),Math.cos(lat),-Math.sin(lat)*Math.sin(lon)]};
}
// Replay camera following along the route once, so seeking never depends on playback history.
export function makeCameraTrack(journey) {
  const follow=(center,position)=>{
    const angle=Math.acos(clamp(dot(center,position),-1,1)),free=20*RAD;
    if(angle<=free)return center;
    const excess=angle-free, ease=1-Math.exp(-Math.pow(excess/(10*RAD),2));
    return slerp(center,position,(excess/angle)*ease);
  };
  let center=vector(journey.landmarks[0]);
  const sample=(leg,stop)=>Array.from({length:241},(_,i)=>{
    if(i)center=follow(center,routePosition(journey,leg,stop*i/240));return center;
  });
  const first=sample(1,journey.alpha1),second=sample(2,journey.alpha2);
  return {first,second,alpha1:journey.alpha1,alpha2:journey.alpha2};
}
export function followCameraAt(track,state) {
  const points=state.leg===2?track.second:track.first;
  const stop=state.leg===2?track.alpha2:track.alpha1;
  const index=clamp(stop?state.alpha/stop:0)*240,left=Math.floor(index);
  return cameraAt(slerp(points[left],points[Math.min(240,left+1)],index-left));
}
export function project(point, camera, radius=218) {
  return [300+radius*dot(point,camera.east), 274-radius*dot(point,camera.north), dot(point,camera.front)];
}
// Clip individual spherical mesh faces against the visible hemisphere before SVG projection.
export function clipFace(face, camera) {
  const result = [];
  for (let i=0;i<face.length;i++) {
    const a=face[i], b=face[(i+1)%face.length], za=dot(a,camera.front), zb=dot(b,camera.front);
    if (za>=0) result.push(a);
    if ((za>=0)!==(zb>=0)) {
      const t=za/(za-zb); result.push(norm(a.map((v,k)=>v+(b[k]-v)*t)));
    }
  }
  return result;
}

const NS='http://www.w3.org/2000/svg';
const element=(name,attributes={})=>{const node=document.createElementNS(NS,name);for(const [k,v] of Object.entries(attributes))node.setAttribute(k,v);return node};
let landPromise;
export function mountInspirationGlobe(host,onScrub){
 const svg=element('svg',{viewBox:'78 52 444 444','aria-label':'Building journey globe'});
 svg.innerHTML=`<defs>
    <radialGradient id="mi-sea" cx="30%" cy="24%" r="88%"><stop stop-color="#b8eff2"/><stop offset=".7" stop-color="#98dee9"/><stop offset="1" stop-color="#8bd0df"/></radialGradient>
    <clipPath id="mi-globe-edge"><circle cx="300" cy="274" r="216"/></clipPath>
    <filter id="mi-shadow" x="-60%" y="-60%" width="220%" height="220%"><feDropShadow dx="0" dy="4" stdDeviation="2" flood-color="#81685d" flood-opacity=".18"/></filter>
  </defs>
  <circle cx="300" cy="274" r="218" fill="url(#mi-sea)" stroke="#648e99" stroke-width="1.5"/>
  <g clip-path="url(#mi-globe-edge)"><path data-land fill="#b4d5a2" stroke="#b4d5a2" stroke-width=".6" stroke-linejoin="round"/></g>
  <path data-grid class="route" visibility="hidden"/>
  <path data-future class="route" stroke="#718c97" stroke-width="2" stroke-dasharray="2 8" opacity=".5"/>
  <path data-trail class="route" stroke="#e79182" stroke-width="4" stroke-dasharray="1 9"/>
  <path data-second-trail class="route" stroke-width="4" stroke-dasharray="1 9"/>
  <g data-pins></g>
  <g data-plane filter="url(#mi-shadow)">
    <path d="M-4 -11 L-27 5 Q-31 10 -25 12 L-5 7 -5 19 -12 24 Q-14 28 -9 28 L0 25 9 28 Q14 28 12 24 L5 19 5 7 25 12 Q31 10 27 5 L4 -11Z" fill="#f1b6a8" stroke="#846d73" stroke-width="2" stroke-linejoin="round"/>
    <path d="M0 -28 Q-7 -28 -7 -15 L-5 19 Q0 25 5 19 L7 -15 Q7 -28 0 -28Z" fill="#fff9e9" stroke="#846d73" stroke-width="2"/>
    <path d="M-4 -17 Q0 -24 4 -17 L4 -11 Q0 -13 -4 -11Z" fill="#9bcddd"/>
    <path d="M0 3 V17" stroke="#e9b18e" stroke-width="3" stroke-linecap="round"/>
  </g>`;
 host.append(svg);
 const land=svg.querySelector('[data-land]'),trail=svg.querySelector('[data-trail]'),second=svg.querySelector('[data-second-trail]'),future=svg.querySelector('[data-future]');
 const pins=svg.querySelector('[data-pins]'),plane=svg.querySelector('[data-plane]');
 plane.setAttribute('tabindex','0');plane.setAttribute('role','slider');plane.setAttribute('aria-label','Scrub the active flight leg');
 plane.style.touchAction='none';plane.style.cursor='grab';
 const branches=element('g');svg.insertBefore(branches,plane);
 let mesh,state,track,camera,drag=null,dead=false;
 if(!landPromise)landPromise=fetch(new URL('./resources/multiple-inspirations/land.json',import.meta.url)).then(r=>{if(!r.ok)throw Error('Globe unavailable');return r.json()}).then(d=>({vertices:d.vertices.map(([lon,lat])=>vector({lat,lon})),triangles:d.triangles}));
 landPromise.then(value=>{if(!dead){mesh=value;if(state)render(state)}}).catch(()=>host.setAttribute('aria-label','Globe unavailable; playback controls remain available'));
 const route=(a,b,stop=1)=>Array.from({length:97},(_,i)=>slerp(a,b,stop*i/96));
 function line(points,lift=3,back=false){
  let path='',open=false;
  for(const point of points){const [x,y,z]=project(point,camera,218+lift);if((back?z>=0:z<0)){open=false;continue}path+=(open?'L':'M')+x.toFixed(1)+','+y.toFixed(1);open=true}return path;
 }
 function render(next){
  if(dead)return;
  if(state?.entry!==next.entry||!track)track=makeCameraTrack(next.entry);
  state=next;const {entry,leg,alpha,choices=[]}=state;
  const [a,b,c]=entry.landmarks.map(vector),junction=b,position=routePosition(entry,leg,alpha);
  const stop=leg===1?entry.alpha1:entry.alpha2,progress=stop>0?clamp(alpha/stop):0;
  camera=followCameraAt(track,{leg,alpha});
  if(mesh){const projected=mesh.vertices.map(p=>project(p,camera));let path='';
   for(const ids of mesh.triangles){let face=ids.map(i=>projected[i]);if(face.every(p=>p[2]<0))continue;
    if(face.some(p=>p[2]<0))face=clipFace(ids.map(i=>mesh.vertices[i]),camera).map(p=>project(p,camera));
    if(face.length>=3)path+='M'+face.map(p=>p[0].toFixed(1)+','+p[1].toFixed(1)).join('L')+'Z';
   }land.setAttribute('d',path);
  }
  trail.setAttribute('d',line(route(a,b,leg===1?progress:1)));
  second.setAttribute('stroke',entry.color);second.setAttribute('d',leg===2?line(route(junction,c,progress)):'');
  future.setAttribute('d',choices.length?'':line(leg===1?route(a,b):route(junction,c)));
  pins.replaceChildren();branches.replaceChildren();
  const pin=(point,label,color,ghost=false)=>{const [x,y,z]=project(point,camera,221);if(z<0&&!ghost)return;
   const g=element('g',{opacity:z<0?.35:1});g.append(element('circle',{cx:x,cy:y,r:5,fill:color,stroke:'#fff9ed','stroke-width':2}));
   const text=element('text',{x:x+9,y:y-9,class:'mi-city'});text.textContent=label;g.append(text);pins.append(g)};
  pin(a,'A','#fff9ed');pin(b,'B','#e79182');
  if(choices.length){for(const choice of choices){const points=route(junction,vector(choice.landmarks[2]));
    for(const rear of [true,false])branches.append(element('path',{d:line(points,3,rear),fill:'none',stroke:choice.color,'stroke-width':3,'stroke-dasharray':'3 6',opacity:rear?.25:1}));
    pin(points.at(-1),choice.cLabel||'C',choice.color,true);
   }
  }else if(leg===2)pin(c,entry.cLabel||'C',entry.color);
  const destination=leg===1?b:c,from=leg===1?a:junction;
  let tangent=destination.map((v,i)=>v-dot(destination,position)*position[i]);
  if(Math.hypot(...tangent)<1e-6)tangent=position.map((v,i)=>v*dot(from,position)-from[i]);
  if(Math.hypot(...tangent)<1e-6)tangent=camera.north;
  const angle=Math.atan2(dot(tangent,camera.east),dot(tangent,camera.north))*180/Math.PI,[x,y]=project(position,camera,229);
  plane.setAttribute('transform',`translate(${x} ${y-8}) rotate(${angle}) scale(.9)`);
  plane.setAttribute('aria-valuemin','0');plane.setAttribute('aria-valuemax',String(leg===1?entry.alpha1:entry.alpha2));
  plane.setAttribute('aria-valuenow',alpha.toFixed(4));plane.setAttribute('aria-valuetext',`Leg ${leg}, ${Math.round(alpha*100)} percent inspiration`);
  plane.setAttribute('aria-disabled',String(choices.length>0));plane.setAttribute('tabindex',choices.length?-1:0);
 }
 const local=event=>{const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());return [p.x,p.y]};
 const down=event=>{if(!state||state.choices?.length)return;event.preventDefault();onScrub('start');const [x,y]=local(event);drag={x,y,value:state.alpha};plane.setPointerCapture(event.pointerId);plane.style.cursor='grabbing'};
 const move=event=>{if(!drag||!state)return;event.preventDefault();const [x,y]=local(event),max=state.leg===1?state.entry.alpha1:state.entry.alpha2;
  const eps=.001,lo=Math.max(0,drag.value-eps),hi=Math.min(max,drag.value+eps);
  const p=project(routePosition(state.entry,state.leg,lo),camera),q=project(routePosition(state.entry,state.leg,hi),camera);
  const scale=Math.max(hi-lo,1e-6),tx=(q[0]-p[0])/scale,ty=(q[1]-p[1])/scale;
  const delta=((x-drag.x)*tx+(y-drag.y)*ty)/Math.max(tx*tx+ty*ty,64);
  drag.value=clamp(drag.value+clamp(delta,-.15,.15),0,max);drag.x=x;drag.y=y;onScrub(drag.value);
 };
 const up=()=>{drag=null;plane.style.cursor='grab'};
 const key=event=>{if(!state||state.choices?.length)return;if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End'].includes(event.key)){event.preventDefault();onScrub(event.key)}};
 plane.addEventListener('pointerdown',down);plane.addEventListener('pointermove',move);plane.addEventListener('pointerup',up);plane.addEventListener('pointercancel',up);plane.addEventListener('lostpointercapture',up);plane.addEventListener('keydown',key);
 return {render,destroy(){dead=true;svg.remove();state=null;drag=null}};
}
