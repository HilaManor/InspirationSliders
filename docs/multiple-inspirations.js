import {mountInspirationGlobe} from './multiple-inspirations-globe.js';

export function nearestFrame(frames,alpha){
 return frames.reduce((best,frame,index)=>Math.abs(frame.alpha-alpha)<Math.abs(frames[best].alpha-alpha)?index:best,0);
}
export async function initializeMultipleInspirations(root){
 const toolbar=root.querySelector('.mi-toolbar'),image=root.querySelector('.mi-frame>img'),frame=root.querySelector('.mi-frame');
 const inputs=root.querySelector('.mi-inputs'),inputImages=inputs.querySelectorAll('img');
 const play=root.querySelector('[data-mi-play]'),back=root.querySelector('[data-mi-back]');
 const branchPanel=root.querySelector('.mi-branches'),choices=root.querySelector('.mi-choices'),results=root.querySelector('.mi-results');
 const message=root.querySelector('.mi-message'),retry=root.querySelector('.mi-retry');
 const selectionPrompt=document.createElement('div');selectionPrompt.className='mi-selection-prompt';selectionPrompt.hidden=true;
 selectionPrompt.textContent='Select how to continue by clicking C1 or C2 on the left';root.querySelector('.mi-globe').append(selectionPrompt);
 const miniHint=document.createElement('p');miniHint.className='mi-mini-hint';miniHint.textContent='Hover/click the mini-results to enlarge';miniHint.hidden=true;inputs.append(miniHint);
 const comparisonBackdrop=document.createElement('div');comparisonBackdrop.className='mi-comparison-backdrop';comparisonBackdrop.hidden=true;
 const comparison=document.createElement('section');comparison.className='mi-comparison';comparison.hidden=true;
 comparison.setAttribute('role','dialog');comparison.setAttribute('aria-label','Compare explored results');
 const compareClose=document.createElement('button');compareClose.type='button';compareClose.className='mi-comparison-close';compareClose.textContent='×';compareClose.setAttribute('aria-label','Close result comparison');
 const compareGrid=document.createElement('div');compareGrid.className='mi-comparison-grid';comparison.append(compareClose,compareGrid);root.append(comparisonBackdrop,comparison);
 let comparisonPinned=false,comparisonTrigger=null,comparisonTimer=0,comparisonGroup=null;
 function closeComparison(restore=false){clearTimeout(comparisonTimer);comparison.hidden=true;comparisonBackdrop.hidden=true;comparisonPinned=false;
  if(restore&&comparisonTrigger?.isConnected)comparisonTrigger.focus();comparisonTrigger=null;
 }
 function refreshComparison(){
  compareGrid.replaceChildren();
  for(const branch of group.branches){
   const figure=document.createElement('figure'),label=document.createElement('figcaption');label.textContent=branch.cLabel+' Result';
   if(saved.get(group.id).has(branch.id)){const img=document.createElement('img');img.src=branch.result;img.alt=branch.cLabel+' completed edit';figure.append(img)}
   else{const pending=document.createElement('div');pending.className='mi-comparison-pending';pending.textContent='Not explored yet';figure.append(pending)}
   figure.append(label);compareGrid.append(figure);
  }
 }
 function openComparison(pinned,trigger){
  if(!pinned&&atChoice)return;
  clearTimeout(comparisonTimer);if(pinned)pause();comparisonPinned=pinned||comparisonPinned;comparisonTrigger=trigger;comparisonGroup=group.id;
  refreshComparison();comparison.hidden=false;comparisonBackdrop.hidden=!comparisonPinned;comparison.setAttribute('aria-modal',String(comparisonPinned));
  if(pinned)compareClose.focus();
 }
 function hoverComparison(trigger){if(!atChoice&&!comparisonPinned&&matchMedia('(hover:hover) and (pointer:fine)').matches){clearTimeout(comparisonTimer);comparisonTimer=setTimeout(()=>{if(!atChoice)openComparison(false,trigger)},150)}}
 function leaveComparison(){if(!comparisonPinned){clearTimeout(comparisonTimer);comparisonTimer=setTimeout(()=>closeComparison(),200)}}
 comparison.addEventListener('pointerenter',()=>clearTimeout(comparisonTimer));comparison.addEventListener('pointerleave',leaveComparison);
 compareClose.onclick=()=>closeComparison(true);comparisonBackdrop.onclick=()=>closeComparison(true);
 const comparisonKey=event=>{if(comparison.hidden)return;if(event.key==='Escape'){event.preventDefault();closeComparison(comparisonPinned)}
  else if(event.key==='Tab'&&comparisonPinned){event.preventDefault();compareClose.focus()}};
 document.addEventListener('keydown',comparisonKey);

 const decoded=new Map(),saved=new Map();
 const loader=window.ExplorerImageLoader?new window.ExplorerImageLoader():null;
 let groups,group,entry,leg=1,index=0,atChoice=false,playing=false,busy=false,visible=false,token=0,request=0,animation=0,timer=0,destroyed=false,retryAction=null;
 const globe=mountInspirationGlobe(root.querySelector('.mi-globe'),scrub);
 const sizeObserver=new ResizeObserver(()=>root.style.setProperty('--mi-frame-size',frame.getBoundingClientRect().width+'px'));sizeObserver.observe(frame);
 const currentFrames=()=>entry.legs[leg-1];
 const isComplete=()=>leg===2&&index===currentFrames().length-1;
 const pause=()=>{playing=false;token++;clearTimeout(timer);cancelAnimationFrame(animation);updateControls();render()};
 function phase(){return atChoice?'choosing':leg===2?(isComplete()?'complete':'second'):'first'}
 function updateControls(){
  if(!entry)return;
  root.dataset.group=group.id;root.dataset.leg=leg;root.dataset.index=index;root.dataset.phase=phase();
  root.classList.toggle('mi-choosing',group.coupled&&atChoice&&!busy);selectionPrompt.hidden=!(group.coupled&&atChoice&&!busy);
  if(atChoice&&!comparisonPinned)closeComparison();
  miniHint.hidden=!(group.coupled&&!atChoice&&leg===2&&saved.get(group.id)?.size>0);
  inputs.children[0].querySelector('figcaption').textContent=atChoice?'A':'A · Original source';
  inputs.children[1].querySelector('figcaption').textContent=atChoice?'B':'B · First inspiration';
  play.textContent=playing?'Pause':'Start';play.disabled=atChoice||busy||(group.coupled&&isComplete());
  back.disabled=busy||(!atChoice&&leg===1&&index===0);
  choices.querySelectorAll('button').forEach(button=>button.disabled=!atChoice||busy);
  branchPanel.hidden=!group.coupled||(!atChoice&&leg===1);
  const second=leg===2&&index>0;inputs.classList.toggle('mi-second',second);
  const cSlot=inputs.querySelector('.mi-c-slot');cSlot.classList.toggle('mi-c-active',second||!branchPanel.hidden);
  cSlot.querySelector('figure').hidden=group.coupled;
  branchPanel.style.setProperty('--mi-choice-count',group.branches.length);
  inputs.querySelectorAll('.mi-future').forEach(node=>node.setAttribute('aria-hidden',String(!second)));
 }
 function render(alpha){
  if(!entry||destroyed)return;alpha??=currentFrames()[index].alpha;
  globe.render({entry,leg,alpha,choices:atChoice?group.branches:[]});
 }
 function showError(error,action){message.textContent='Could not load this image. Please retry.';retry.hidden=false;retryAction=action;playing=false;updateControls()}
 async function decode(url){
  if(decoded.has(url))return decoded.get(url);
  if(loader){const loaded=await loader.load([url]);if(!loaded[0])throw Error('Image not available')}
  const next=new Image();next.src=url;await next.decode();
  decoded.set(url,next);while(decoded.size>6)decoded.delete(decoded.keys().next().value);
  return next;
 }
 async function display(nextLeg,nextIndex){
  const selectedEntry=entry,id=++request,url=selectedEntry.legs[nextLeg-1][nextIndex].src;
  busy=true;frame.setAttribute('aria-busy','true');updateControls();
  try{
   await decode(url);if(destroyed||id!==request||entry!==selectedEntry)return false;
   leg=nextLeg;index=nextIndex;image.src=url;image.alt=`Edited building, leg ${leg}, inspiration strength ${currentFrames()[index].alpha}`;
   inputImages[2].src=entry.junction;inputImages[3].src=entry.secondInspiration;
   message.textContent='';retry.hidden=true;busy=false;root.classList.remove('mi-switching');frame.setAttribute('aria-busy','false');
   if(leg===1&&index===currentFrames().length-1&&group.coupled){playing=false;atChoice=true}
   if(leg===2&&index===currentFrames().length-1&&group.coupled){saved.get(group.id).add(entry.id);playing=false;drawResults()}
   updateControls();render();return true;
  }catch(error){if(id===request&&!destroyed){busy=false;frame.setAttribute('aria-busy','false');showError(error,()=>display(nextLeg,nextIndex))}return false}
 }
 function drawResults(){
  results.replaceChildren();
  for(const branch of group.branches){
   const slot=document.createElement('span');slot.className='mi-result';slot.dataset.example=branch.id;
   const label=document.createElement('span');label.className='mi-thumb-label';label.textContent=branch.cLabel+' Result';
   if(saved.get(group.id).has(branch.id)){
    const button=document.createElement('button');button.type='button';button.className='mi-open-comparison';
    button.setAttribute('aria-label','Compare '+branch.cLabel+' result');button.setAttribute('aria-haspopup','dialog');
    const img=document.createElement('img');img.src=branch.result;img.alt=branch.cLabel+' completed edit';button.append(img);slot.append(button);
    button.onclick=()=>openComparison(true,button);button.addEventListener('pointerenter',()=>hoverComparison(button));button.addEventListener('pointerleave',leaveComparison);
    slot.classList.add('filled');slot.style.setProperty('--route',branch.color);
   }slot.append(label);results.append(slot);
  }
  if(!comparison.hidden&&comparisonGroup===group.id)refreshComparison();
 }
 async function choose(id){
  if(!atChoice||busy)return;pause();entry=group.branches.find(branch=>branch.id===id);atChoice=false;
  if(await display(2,0)){playing=true;token++;updateControls();schedule(token)}
 }
 async function select(next){
  closeComparison();pause();request++;root.classList.add('mi-switching');group=next;entry=group.branches[0];leg=1;index=0;atChoice=false;busy=false;
  if(!saved.has(group.id))saved.set(group.id,new Set());
  toolbar.querySelectorAll('button').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.group===group.id)));
  inputImages[0].src=entry.source;inputImages[1].src=entry.firstInspiration;
  inputImages[0].alt=entry.landmarks[0].name;inputImages[1].alt=entry.landmarks[1].name;
  inputImages[2].alt='First edited output';inputImages[3].alt='Second inspiration';
  choices.replaceChildren();
  for(const branch of group.branches){
   const button=document.createElement('button');button.type='button';button.className='mi-choice';button.dataset.branch=branch.id;
   button.style.setProperty('--route',branch.color);button.setAttribute('aria-label',`Continue toward ${branch.cLabel}, second inspiration`);button.title=branch.cLabel;
   const img=document.createElement('img');img.src=branch.secondInspiration;img.alt=branch.landmarks[2].name;const label=document.createElement('span');label.className='mi-choice-label';label.textContent=branch.cLabel;
   button.append(img,label);button.onclick=()=>choose(branch.id);choices.append(button);
  }
  drawResults();await display(1,0);
 }
 const delay=ms=>new Promise(resolve=>{timer=setTimeout(resolve,ms)});
 async function schedule(id){
  if(!playing||id!==token||destroyed)return;
  const frames=currentFrames(),last=index===frames.length-1;
  let nextLeg=leg,nextIndex=index+1;
  if(last){if(leg===1){nextLeg=2;nextIndex=1}else{nextLeg=1;nextIndex=0}}
  const duration=index===0?(leg===1?400:120):2000/(frames.length-1)+(last?800:0);
  const from=frames[index].alpha,to=!last&&index>0?frames[nextIndex].alpha:from;
  try{await decode(entry.legs[nextLeg-1][nextIndex].src)}catch(error){if(id===token)showError(error,()=>{playing=true;token++;updateControls();schedule(token)}) ;return}
  if(!playing||id!==token)return;
  const started=performance.now();let lastPaint=0;
  function animate(now){if(!playing||id!==token)return;if(now-lastPaint>=32){render(from+(to-from)*Math.min(1,(now-started)/duration));lastPaint=now}animation=requestAnimationFrame(animate)}
  animation=requestAnimationFrame(animate);await delay(duration);cancelAnimationFrame(animation);
  if(!playing||id!==token)return;
  if(await display(nextLeg,nextIndex))if(playing&&id===token)schedule(id);
 }
 function scrub(value){
  if(!entry||atChoice)return;
  pause();if(value==='start')return;
  const frames=currentFrames();let next;
  if(typeof value==='number')next=nearestFrame(frames,value);
  else if(value==='Home')next=0;
  else if(value==='End')next=frames.length-1;
  else next=Math.max(0,Math.min(frames.length-1,index+(['ArrowRight','ArrowUp'].includes(value)?1:-1)));
  display(leg,next);
 }
 play.onclick=()=>{if(playing){pause();return}if(busy||atChoice)return;playing=true;token++;updateControls();schedule(token)};
 back.onclick=async()=>{pause();request++;if(leg===2){atChoice=group.coupled;await display(1,entry.legs[0].length-1)}else{atChoice=false;await display(1,0)}};
 retry.onclick=()=>{retry.hidden=true;message.textContent='';retryAction?.()};
 const observer=new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;if(!visible)pause()});observer.observe(root);
 const visibility=()=>{if(document.hidden)pause()};document.addEventListener('visibilitychange',visibility);
 try{
  const response=await fetch(new URL('./resources/multiple-inspirations/manifest.json',import.meta.url));if(!response.ok)throw Error('Manifest unavailable');
  ({groups}=await response.json());
  for(const item of groups)item.branches.forEach((branch,index)=>branch.cLabel=item.coupled?`C${index+1}`:'C');
  let previousCoupled=false;
  for(const item of groups){
   if(item.coupled&&!previousCoupled){const divider=document.createElement('span');divider.className='mi-toolbar-divider';divider.setAttribute('aria-hidden','true');toolbar.append(divider)}
   previousCoupled=item.coupled;
   const button=document.createElement('button');button.type='button';button.className='mi-example';button.dataset.group=item.id;
   const label=item.branches[0].landmarks.map(p=>p.city.split(',')[0]).join(' → ');
   button.setAttribute('aria-label',`Explore ${item.coupled?'branching journey':'journey'}: ${label}`);button.setAttribute('aria-pressed','false');
   const strip=document.createElement('span');strip.className='mi-thumbs';strip.style.setProperty('--count',item.toolbar.length);
   item.toolbar.forEach((url,i)=>{const img=document.createElement('img');img.src=url;img.alt=i===0?'Source':i===1?'First inspiration':'Second inspiration';img.loading='lazy';strip.append(img)});
   button.append(strip);button.onclick=()=>select(item);toolbar.append(button);
  }
  await select(groups[0]);
 }catch(error){message.textContent='Could not load the journeys. Please reload the page.'}
 return {destroy(){destroyed=true;pause();request++;observer.disconnect();sizeObserver.disconnect();closeComparison();document.removeEventListener('keydown',comparisonKey);comparison.remove();comparisonBackdrop.remove();selectionPrompt.remove();miniHint.remove();document.removeEventListener('visibilitychange',visibility);globe.destroy();decoded.clear()}};
}
const root=document.getElementById('multiple-inspirations');
if(root){
 const startup=new IntersectionObserver(entries=>{if(entries[0].isIntersecting){startup.disconnect();
  initializeMultipleInspirations(root).then(component=>window.addEventListener('pagehide',()=>component.destroy(),{once:true}));
 }},{rootMargin:'600px'});startup.observe(root);
}

// Warm the browser cache after the top explorer's full preload, even before this section is visible.
async function preloadInspirationImages(){
 await window.topExplorerPreloaded;
 const response=await fetch(new URL('./resources/multiple-inspirations/manifest.json',import.meta.url));
 if(!response.ok)return;
 const {groups}=await response.json(),urls=new Set();
 for(const group of groups){
  group.toolbar.forEach(url=>urls.add(url));
  for(const branch of group.branches){
   for(const key of ['source','firstInspiration','junction','secondInspiration','result'])urls.add(branch[key]);
   branch.legs.flat().forEach(frame=>urls.add(frame.src));
  }
 }
 const preload=new window.ExplorerImageLoader();
 preload.prioritize([...urls]);preload.backgroundEnabled=true;preload.pump();
}
if(root){
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',()=>preloadInspirationImages().catch(()=>{}),{once:true});
 else preloadInspirationImages().catch(()=>{});
}
