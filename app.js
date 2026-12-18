'use strict';
const $ = (selector, root=document) => root.querySelector(selector);
const $$ = (selector, root=document) => [...root.querySelectorAll(selector)];
const icon = name => '<svg class="icon" aria-hidden="true"><use href="#'+name+'"/></svg>';
const setButton = (node, symbol, name) => {
  node.innerHTML=icon(symbol);
  node.title=name;
  node.setAttribute('aria-label',name);
};
const fmtTime = secs => Math.floor(secs/60)+':'+String(Math.floor(secs%60)).padStart(2,'0');
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');
const html=document.documentElement;
function syncTheme(){
  const dark=html.dataset.theme==='dark';
  setButton($('#theme'),dark?'sun':'moon',dark?'Switch to light theme':'Switch to dark theme');
}
syncTheme();
$('#theme').onclick=()=>{
  html.dataset.theme=html.dataset.theme==='dark'?'light':'dark';
  try{localStorage.setItem('grounding-theme',html.dataset.theme)}catch{}
  syncTheme();
};
const menu=$('#menu-toggle');
function toggleMenu(open) {
  $('#links').classList.toggle('open',open);
  menu.setAttribute('aria-expanded',String(open));
  setButton(menu,open?'close':'menu',open?'Close sections':'Sections');
}
menu.onclick=()=>toggleMenu(!$('#links').classList.contains('open'));
document.addEventListener('click',e=>{if(!e.composedPath().includes(menu) && $('#links').classList.contains('open'))toggleMenu(false)});
const navLinks=$$('nav a');
function highlightNav(){
  const active=navLinks.filter(a=>$(a.hash).getBoundingClientRect().top<innerHeight*.3).pop();
  for (const a of navLinks) {
    const selected=scrollY+innerHeight>=html.scrollHeight-4?a===navLinks.at(-1):a===active;
    if(selected)a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  }
}
addEventListener('scroll',highlightNav,{passive:true});
addEventListener('resize',highlightNav);
highlightNav();

function syncFullscreen(){
  for(const node of $$('#scene,.deck')){
    const large=document.fullscreenElement===node||node.classList.contains('expanded');
    setButton($('.expand',node),large?'min':'full',large?'Exit fullscreen':'Fullscreen');
  }
}
function fullControl(node){
  $('.expand',node).addEventListener('click',async()=>{
    if(document.fullscreenElement)await document.exitFullscreen();
    else if(node.requestFullscreen && !node.classList.contains('expanded')){
      try{await node.requestFullscreen()}catch{node.classList.add('expanded')}
    }else node.classList.toggle('expanded');
    syncFullscreen();
  });
}
document.addEventListener('fullscreenchange',syncFullscreen);
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){
    if($('dialog[open]'))return;
    if($('#links').classList.contains('open'))toggleMenu(false);
    $('.expanded')?.classList.remove('expanded');
    syncFullscreen();
  }
});

// One clock per deck. The longest video leads, shorter clips hold their last frame.
const decks=[];
class Replay {
  constructor(node,paired=false){
    this.node=node;this.paired=paired;
    this.videos=$$('video',node);
    $('.transport',node).append($('#transport').content.cloneNode(true));
    this.range=$('input',node);this.toggle=$('.toggle',node);
    this.speed=1;this.frame=0;this.version=0;this.running=false;
    this.toggle.onclick=()=>this.flip();
    $('.display',node).onclick=e=>{if(!e.target.closest('.side-title'))this.flip()};
    $('.restart',node).onclick=()=>{this.pause();this.seek(0);this.start()};
    $('.speed',node).onclick=e=>{
      const options=[.5,1,1.5,2];
      this.speed=options[(options.indexOf(this.speed)+1)%options.length];
      e.currentTarget.textContent=this.speed+'×';
      for(const v of this.videos)v.playbackRate=this.speed;
    };
    this.range.oninput=()=>{
      if(this.running){this.resume=true;this.pause()}
      this.seek(Number(this.range.value));
    };
    this.range.onchange=()=>{if(this.resume){this.resume=false;this.start()}};
    this.videos.forEach(v=>{
      v.onloadedmetadata=()=>{
        v.playbackRate=this.speed;
        if(!this.running&&this.elapsed>0)v.currentTime=Math.min(this.elapsed,v.duration);
      };
      v.onerror=()=>{if(v.hasAttribute('src'))this.failed()};
      v.onended=()=>{if(this.running&&v===this.clock){this.pause();this.render(this.total)}};
    });
    fullControl(node);decks.push(this);
  }
  choose(scene){
    this.pause();this.resume=false;
    this.scene=scene;
    this.total=this.paired?Math.max(...scene.times):scene.times[1];
    this.range.max=this.total;
    this.clock=this.videos[this.paired?scene.times.indexOf(this.total):0];
    $('.media-error',this.node).hidden=true;
    this.videos.forEach((v,i)=>{
      if(v.localURL)URL.revokeObjectURL(v.localURL);
      v.localURL=null;v.pending=null;
      v.removeAttribute('src');
      const base='assets/media/'+scene.id+(i===0&&this.paired?'-sft':'-rl');
      v.dataset.src=base+'.mp4';v.poster=base+'.webp';v.load();
      v.setAttribute('aria-label',(i===0&&this.paired?'SFT only':'GroundingVLN')+' · '+scene.title);
    });
    if(this.paired){
      $('.paired-instruction').textContent='“'+scene.steps.map(s=>s[1]).join(' ')+'”';
      $('.observation').textContent=scene.insight;
      const status=$('.outcome',this.node);
      status.classList.toggle('success',scene.sft);
      status.innerHTML=scene.sft?icon('check')+'Success':icon('close')+'Failed';
    }else{
      $('#subtasks').replaceChildren();
      for(const step of scene.steps){
        const span=document.createElement('span');
        span.textContent=step[1]+' ';$('#subtasks').append(span);
      }
    }
    this.step=-1;
    this.render(0);
  }
  async load(){
    // Simple loopback servers may ignore byte ranges. Load only the selected clip
    // into a seekable Blob in that case. Static hosts and file URLs stream normally.
    const local=['localhost','127.0.0.1','[::1]'].includes(location.hostname);
    await Promise.all(this.videos.map(async v=>{
      if(v.hasAttribute('src')&&!v.error)return;
      if(v.pending)return v.pending;
      const source=v.dataset.src;
      const prepare=async()=>{
        if(local){
          const r=await fetch(source);
          if(!r.ok)throw Error(r.statusText);
          const blob=await r.blob();
          if(v.dataset.src!==source)return;
          v.localURL=URL.createObjectURL(blob);
        }
        v.preload='auto';v.src=v.localURL||source;v.load();
        v.playbackRate=this.speed;
      };
      v.pending=prepare();
      try{await v.pending}finally{if(v.dataset.src===source)v.pending=null}
    }));
  }
  async seek(t){
    const version=this.version;
    this.render(t);
    try{
      await this.load();
      if(this.version!==version||this.elapsed!==t)return;
      for(const v of this.videos)v.currentTime=Math.min(t,v.duration||this.total);
    }catch{if(this.version===version)this.failed()}
  }
  render(t){
    this.elapsed=t;
    this.range.value=t;
    this.range.style.setProperty('--progress',Math.min(100,100*t/this.total)+'%');
    const label=fmtTime(t)+' / '+fmtTime(this.total);
    if(label!==this.lastLabel){
      $('.timer',this.node).textContent=label;this.range.setAttribute('aria-valuetext',label);
      this.lastLabel=label;
    }
    this.renderStep(t);
  }
  renderStep(t){
    if(!this.paired){
      const index=this.scene.steps.filter(s=>t>=s[0]).length-1;
      if(index!==this.step){
        this.step=index;
        $$('#subtasks span').forEach((s,i)=>s.classList.toggle('current',i===index));
      }
    }
  }
  update(){
    if(!this.running)return;
    const t=this.clock.currentTime;
    for(const v of this.videos){
      if(v===this.clock||v.readyState<2||v.seeking)continue;
      if(t>=v.duration){
        if(!v.paused)v.pause();
        if(v.duration-v.currentTime>.075)v.currentTime=v.duration-.04;
      }else if(Math.abs(v.currentTime-t)>.12){
        v.currentTime=t;
        if(v.paused)v.play().catch(()=>{});
      }
    }
    this.render(t);
    this.frame=requestAnimationFrame(()=>this.update());
  }
  async start(){
    for(const other of decks)if(other!==this)other.pause();
    if(this.elapsed>=this.total-.025)this.seek(0);
    const version=++this.version;
    this.running=true;
    this.node.classList.add('playing');
    $('.media-error',this.node).hidden=true;
    setButton(this.toggle,'pause','Pause');
    try{
      await this.load();
      if(version!==this.version)return;
      await Promise.all(this.videos.map((v,i)=>{
        const end=this.scene.times[this.paired?i:1];
        if(this.elapsed>=end-.01&&v!==this.clock){v.currentTime=end-.04;return}
        if(Math.abs(v.currentTime-this.elapsed)>.08)v.currentTime=this.elapsed;
        return v.play();
      }));
      if(version===this.version)this.update();
    }catch{if(version===this.version)this.failed()}
  }
  pause(){
    this.version++;cancelAnimationFrame(this.frame);
    this.running=false;
    this.node.classList.remove('playing');
    setButton(this.toggle,'play','Play');
    for(const v of this.videos)v.pause();
  }
  flip(){if(this.running)this.pause();else this.start()}
  failed(){
    this.pause();
    const error=$('.media-error',this.node);
    error.textContent='Playback interrupted. Press play to retry, or choose a different route.';
    error.hidden=false;
  }
}
function routes(player,group,scenes){
  for(const scene of scenes){
    const btn=document.createElement('button');
    btn.innerHTML=player.paired?scene.title:'<img src="assets/media/'+scene.id+'.webp" loading="lazy" alt=""><span>'+scene.title+'<small>Episode '+scene.id+' · '+fmtTime(scene.times[1])+'</small></span>';
    btn.onclick=()=>{
      if(player.scene===scene)return;
      for(const option of $$('button',group))option.setAttribute('aria-pressed',String(option===btn));
      player.choose(scene);
      if(group.scrollWidth>group.clientWidth)group.scrollLeft=btn.offsetLeft-group.firstChild.offsetLeft;
    };
    group.append(btn);
  }
  group.firstChild.click();
}
routes(new Replay($('#replay')),$('.playlist'),replayScenes);
routes(new Replay($('#pair'),true),$('#choices'),comparisonScenes);
// Each chapter holds the recorded decision frame, then shows the actual motion.
class DecisionReplay extends Replay {
  constructor(){
    super($('#scene'));
    const root=this.node;
    this.clock=this.videos[0];
    this.total=traceSeconds*traceSteps.length;
    this.range.max=this.total;
    this.range.setAttribute('aria-label','Navigation step and playback position');
    this.scene={times:[null,this.total]};
    this.dialog=$('#trace');
    this.toggle.insertAdjacentHTML('afterend',
      '<button class="icon-only prev" aria-label="Previous step" title="Previous step">'+icon('prev')+'</button>'+
      '<button class="icon-only next" aria-label="Next step" title="Next step">'+icon('next')+'</button>');
    for(const b of $$('.prev,.next',root)){
      b.onclick=()=>this.jump(b.classList.contains('prev')?-1:1);
    }
    root.addEventListener('keydown',e=>{
      if(e.target===this.range||e.altKey||e.ctrlKey||e.metaKey)return;
      if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
        e.preventDefault();this.jump(e.key==='ArrowLeft'?-1:1);
      }
    });
    $('.open-trace',root).onclick=()=>{
      this.pause();
      this.dialog.showModal();
      this.showTrace();
    };
    $('.close-trace',root).onclick=()=>this.dialog.close();
    this.dialog.onclick=e=>{if(e.target===this.dialog)this.dialog.close()};
    this.render(0);
  }
  jump(by){
    const target=this.step+by;
    if(!traceSteps[target])return;
    this.pause();
    this.seek(target*traceSeconds);
  }
  renderStep(t){
    const index=Math.min(traceSteps.length-1,Math.floor(t/traceSeconds));
    const data=traceSteps[index];
    const end=traceSteps[index+1]?.frame??308;
    const motionAt=(index+1)*traceSeconds-(end-data.frame)/15;
    // Single-camera annotations are valid only before the camera moves.
    $('.camera-pins',this.node).hidden=t>=motionAt && index<traceSteps.length-1;
    if(index===this.step)return;
    this.step=index;
    const label='Step '+String(index+1).padStart(2,'0')+' / '+traceSteps.length;
    $('.step-count',this.node).textContent=label;
    $('.trace-nav strong',this.node).textContent=label+' · '+data.action;
    for(const el of $$('.prev',this.node))el.disabled=index===0;
    for(const el of $$('.next',this.node))el.disabled=index===traceSteps.length-1;
    const arrow=data.action==='Stop'?'check':data.action==='Move forward'?'forward':'turn';
    const action=$('.action-label',this.node);
    action.innerHTML=icon(arrow)+data.action;
    action.classList.toggle('left-turn',data.action==='Turn left');
    $('.scene-task',this.node).textContent=kitchenReplay.steps[data.task][1];
    $('.thought',this.node).innerHTML=data.brief
      .replace(/\*([^*]+)\*/g,'<b>$1</b>').replace(/~([^~]+)~/g,'<strong>$1</strong>');
    const pin=([name,x,y,lx,ly],type)=>'<div class="pin '+type+'">'+
      '<svg viewBox="0 0 100 100" preserveAspectRatio="none"><line x1="'+x+'" y1="'+y+'" x2="'+lx+'" y2="'+ly+'"/></svg>'+
      '<i style="left:'+x+'%;top:'+y+'%"></i><span style="left:'+lx+'%;top:'+ly+'%">'+name+'</span></div>';
    let pins=pin(data.pin,'landmark');
    if(data.goalLabel){
      // The central camera spans 586 of the 1246 panorama pixels, starting at x=330.
      const [,x,y]=data.text.match(/\|(\d+),(\d+)\]\.$/);
      pins+=pin(['Pixel goal',(x*1.246-330)/5.86,y/10,...data.goalLabel],'goal');
    }
    $('.camera-pins',this.node).innerHTML=pins;
    if(this.dialog.open)this.showTrace();
  }
  showTrace(){
    const data=traceSteps[this.step], dialog=this.dialog;
    const view=$('.trace-viewport',dialog), image=$('img',view);
    const ring=$('.trace-ring',view), text=$('.transcript',dialog);
    image.alt='Recorded left, front and right views at step '+(this.step+1)+' with model predictions';
    image.src='assets/media/trace/view-'+String(this.step+1).padStart(2,'0')+'.webp';
    $('.trace-task',dialog).textContent=kitchenReplay.steps[data.task][1];
    text.innerHTML=data.text.replace(/([\[{])([^|\]}]+)\|(\d+),(\d+)[\]}]/g,(_,tag,name,x,y)=>
      '<button class="'+(tag==='['?'target':'object')+'" data-x="'+x+'" data-y="'+y+'" aria-pressed="false">'+
       name+' <span>['+x+', '+y+']</span></button>');
    const tags=$$('button',text);
    const locate=button=>{
      for(const tag of tags)tag.setAttribute('aria-pressed',String(tag===button));
      const {x,y}=button.dataset;
      ring.hidden=false;
      ring.classList.toggle('target',button.classList.contains('target'));
      ring.style.left=x/10+'%';ring.style.top=y/10+'%';
      view.scrollLeft=image.clientWidth*x/1000-view.clientWidth/2;
    };
    for(const button of tags){
      button.onfocus=button.onclick=()=>locate(button);
      button.onmouseenter=()=>locate(button);
    }
    locate(tags[0]);
    text.scrollTop=0;
    dialog.scrollTop=0;
  }
}
const opening=new DecisionReplay();
if(!reducedMotion.matches)opening.start();
const pauseOffscreen=new IntersectionObserver(entries=>{for(const entry of entries)if(!entry.isIntersecting&&!document.fullscreenElement)decks.find(d=>d.node===entry.target)?.pause()});
decks.forEach(d=>pauseOffscreen.observe(d.node));
document.addEventListener('visibilitychange',()=>{if(document.hidden)decks.forEach(d=>d.pause())});

// Method figures
const lightbox=$('#lightbox');
for(const zoom of $$('.zoom')){
  zoom.onclick=()=>{
    const img=$('img',lightbox);
    img.src='assets/'+zoom.dataset.image+'.webp';
    img.alt=$('.art[data-image="'+zoom.dataset.image+'"] img').alt;
    $('.zoom-level').classList.remove('large');
    lightbox.showModal();
  };
}
$('.zoom-level').onclick=e=>e.currentTarget.classList.toggle('large');
$('.icon-only',lightbox).onclick=()=>lightbox.close();
lightbox.onclick=e=>{if(e.target===lightbox)lightbox.close()};
const stageButtons=$$('.stages button');
stageButtons.forEach((b,i)=>b.onclick=()=>{
  stageButtons.forEach((item,j)=>item.setAttribute('aria-pressed',String(i===j)));
  $$('.stage-path').forEach((path,j)=>path.classList.toggle('active',i===j));
  $('#stage-image').src='assets/stage'+i+'.webp';
  $('#stage-image').alt=b.textContent+' decision view';
});
stageButtons[0].click();
$('.heat input').oninput=e=>{
  const p=Number(e.target.value);
  $('.heat').style.setProperty('--divide',p+'%');
  $$('.img-label')[0].hidden=p<24;
  $$('.img-label')[1].hidden=p>76;
};

// Results
const mainMetrics=(group,values)=>Array.from({length:4},(_,i)=>{
  const metric=values[i];
  return '<td class="'+group+'">'+(metric==null?'—':metric.toFixed(i===0?2:1))+'</td>';
}).join('');
$('#main-results tbody').innerHTML=mainResults.map(([name,ref,data,params,r2r,rxr])=>{
  const note=name==='AwareVLN'?'<sup>†</sup>':name==='ABot-N0'?'<sup>‡</sup>':'';
  const group=name==='GroundingVLN'?'ours':['InstructNav','VLN-R1'].includes(name)?'group-start':'';
  return '<tr class="'+group+'"><th scope="row">'+name+' <span>'+ref+'</span></th>'+
    '<td class="training">'+(data??'—')+note+'</td><td class="training">'+(params??'—')+'</td>'+
    mainMetrics('r2r',r2r)+mainMetrics('rxr',rxr)+'</tr>';
}).join('');
const benchmarkButtons=$$('.benchmark-switch button');
for(const button of benchmarkButtons){
  button.onclick=()=>{
    $('.benchmark').dataset.view=button.dataset.view;
    for(const item of benchmarkButtons)item.setAttribute('aria-pressed',String(button===item));
  };
}
const tableElement=(title,cols,rows)=>{
  const cell=(x,j)=>x==null?'—':typeof x==='number'?x.toFixed(cols[j].endsWith('NE')?2:1):x;
  return '<div class="table-scroll" tabindex="0" role="region" aria-label="'+title+'"><table><caption>'+title+'</caption><thead><tr>'+
    cols.map(col=>'<th scope="col">'+col+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(row=>'<tr class="'+(row[0]==='GroundingVLN'?'ours':'')+'">'+cols.map((c,j)=>'<td>'+cell(row[j],j)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
};
$('#table-area').innerHTML=resultTables.map(args=>tableElement(...args)).join('');
$('#gains').innerHTML=gains.map(([label,ref,base,sr])=>
  '<div class="gain"><div><strong>'+label+'</strong><b>+'+(sr-base).toFixed(1)+' pp</b></div><p>'+ref+' '+base+'% · GroundingVLN '+sr+'%</p></div>').join('');
const points=mainResults.filter(([name,,count])=>count && /[MK]$/.test(count) && !name.includes('SPF'))
  .map(([name,,count,,r2r])=>[name,count,r2r[2]]);
$('.points-list div').innerHTML=tableElement('R2R-CE val_unseen',['Method','Samples','SR (%)'],points);
function drawGraph(){
  const root=$('#scatter'),w=Math.round(root.clientWidth);
  if(w<150||w===drawGraph.width)return;
  drawGraph.width=w;
  const h=w<420?298:340, x=v=>46+(w-68)*Math.log10(v/.1)/Math.log10(360);
  const y=v=>14+(75-v)*(h-77)/50;
  const text=(a,b,str,cls='',pos='middle')=>'<text x="'+a+'" y="'+b+'" text-anchor="'+pos+'" class="'+cls+'">'+str+'</text>';
  let out='<svg viewBox="0 0 '+w+' '+h+'" role="group" aria-label="R2R-CE success rate by training samples. Focus a method to see its values.">';
  for(let value=30;value<=70;value+=10){
    out+='<line class="axis" x1="46" x2="'+(w-22)+'" y1="'+y(value)+'" y2="'+y(value)+'"/>'+text(38,y(value)+4,value+'%','','end');
  }
  for(const v of [.1,1,10,30])out+=text(x(v),h-36,v===.1?'100K':v+'M');
  out+=text(w/2,h-6,'Training samples (log scale)');
  points.forEach(([name,count,sr],i)=>{
    const px=x(parseFloat(count.replace('~',''))*(count.endsWith('K') ? 0.001 : 1));
    const py=y(sr),ours=name==='GroundingVLN';
    out+='<circle tabindex="0" role="button" cx="'+px+'" cy="'+py+'" data-i="'+i+'" r="'+(ours?8:5.6)+'" class="'+(ours?'ours':'')+'" aria-label="'+name+', '+count+' samples, '+sr+'% success"></circle>';
    if(ours)out+=text(px-4,py-15,name,'label teal','start');
    if(name==='ABot-N0'&&w>430)out+=text(px+4,py-15,name,'label','end');
    if(name==='NaVid'||(w>500&&name==='MapDream'))out+=text(px-10,py+4,name,'label','end');
  });
  root.innerHTML=out+'</svg>';
  const dots=$$('circle',root);
  for(const dot of dots){
    const pick=()=>{
      const [name,count,sr]=points[+dot.dataset.i];
      dots.forEach(c=>c.classList.toggle('chosen',c===dot));
      $('.readout').innerHTML='<b>'+name+'</b> · '+count+' samples · '+sr+'% SR';
    };
    dot.onmouseenter=dot.onfocus=dot.onclick=pick;
    dot.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();pick()}};
  }
  dots.at(-1).onclick();
}
new ResizeObserver(drawGraph).observe($('#scatter'));
drawGraph();
let copyTimeout;
$('#copy').onclick=async()=>{
  let ok=false;
  try{await navigator.clipboard.writeText($('#bib').textContent);ok=true}
  catch{
    const range=document.createRange();
    range.selectNodeContents($('#bib'));
    const s=getSelection();s.removeAllRanges();s.addRange(range);
    try{ok=document.execCommand('copy')}catch{}
    if(ok)s.removeAllRanges();
  }
  $('#copy-status').textContent=ok?'Citation copied.':'Citation selected. Use your device’s Copy command.';
  $('#copy').innerHTML=ok?icon('check')+'Copied':icon('copy-icon')+'Copy BibTeX';
  clearTimeout(copyTimeout);
  copyTimeout=setTimeout(()=>{$('#copy').innerHTML=icon('copy-icon')+'Copy BibTeX';$('#copy-status').textContent=''},2600);
};
syncFullscreen();
