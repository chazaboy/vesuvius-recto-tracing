"""Offline HTML template for the local compare command. No CT is distributed with the template."""
PAGE=r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Review a sheet · RC14</title>
<style>
:root{color-scheme:dark;--ink:#eff5f3;--muted:#a4b6bc;--line:#35424a;--paper:#11191e;--card:#1b262d;--mint:#92efd0}
*{box-sizing:border-box}
body{margin:0 auto;padding:clamp(1rem,2vw,2rem);max-width:1640px;background:var(--paper);color:var(--ink);font:15px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,.row,.control,label{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
header{justify-content:space-between;border-bottom:1px solid var(--line);padding-bottom:1em}h1,h2,h3,figure,p{margin:0}
h1{font-size:clamp(1.35em,2vw,1.9em);letter-spacing:-.035em}h2{font-size:1.05rem}h3{font-size:.96rem}
h2 span,small,.note,footer{font-size:13px;color:var(--muted);font-weight:400}.eyebrow{color:var(--mint);font-size:12px;text-transform:uppercase;letter-spacing:.12em}
main{display:grid;gap:clamp(12px,2vw,32px);grid-template-columns:minmax(0,1.04fr) minmax(0,1fr);padding:1.2rem 0}article,aside{min-width:0}
article{align-self:start;position:sticky;top:1rem}.row{justify-content:space-between}.slab{margin-top:.85rem;border:1px solid var(--line);background:var(--card);border-radius:8px;overflow:hidden}
button,input{font:inherit;accent-color:var(--mint);cursor:pointer}button{border:1px solid #4b626e;border-radius:5px;color:var(--ink);background:#24333d;padding:.32rem .7rem}
button:hover,button:focus-visible{border-color:var(--mint)}button[disabled]{cursor:default;opacity:.46}label{cursor:pointer;gap:4px}input[type=range]{min-width:5em;flex:1}
#xy{display:block;width:100%;height:auto;cursor:crosshair;background:#1e303e}
#controls{padding:.75rem}.control{padding:.4em 0}.tools{font-size:13px;gap:1rem;display:flex;flex-wrap:wrap}
#slices{flex:1;min-width:5em}#legend{display:flex;flex-wrap:wrap;gap:6px 1em;margin:.4rem 0}#legend label{font-size:14px}
#panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:.85rem}
#panels figure{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden;min-width:0}
#panels figure:only-child{grid-column:1/-1}
figcaption{padding:.6rem .75rem;overflow-wrap:anywhere}
.fig{position:relative;cursor:crosshair;aspect-ratio:1;background:#1e303e}
.fig img,.fig canvas{position:absolute;inset:0;display:block;width:100%;height:100%;image-rendering:pixelated}
.fig canvas{touch-action:manipulation}#pos{font:13px ui-monospace,monospace;color:var(--mint);word-break:break-word}
#readout{padding:.4rem 0}#status{min-height:1.7em;font-size:13px;color:#ffd09b}#warn{color:#ffd09b}
#volume{font-weight:550}#how{margin-top:1rem;max-width:70ch;color:var(--muted);font-size:14px}
footer{border-top:1px solid var(--line);padding:1rem 0}details{margin:.7em 0}summary{cursor:pointer}
@media(max-width:885px){main{grid-template-columns:1fr}article{position:static}}
@media(max-width:500px){#panels{grid-template-columns:1fr}button{padding:.32rem .46rem}}
</style></head>
<body><header>
<div><div class="eyebrow">RC14 &nbsp; / &nbsp; Local review</div><h1>Check the sheet on the scan</h1></div>
<div><div id="volume"></div><div class="note" id="units"></div></div>
</header>
<main><article>
<div class="row"><h2>Native XY <span id="at"></span></h2><div class="tools">
<label><input type="checkbox" id="outline" checked>Traces</label>
<label><input type="checkbox" id="pointer" checked>Point</label>
</div></div>
<div class="slab"><canvas id="xy" aria-label="CT cross section with surface intersections"></canvas>
<div id="controls"><div class="control"><button id="prev" aria-label="Previous plane">−</button>
<input type="range" id="slices" step="1" min="0" aria-label="XY plane">
<button id="next" aria-label="Next plane">+</button><button id="reset">Reset</button></div>
<div id="legend"></div><div class="note" id="xyInfo"></div></div></div>
<div id="readout" class="row"><span id="pos"></span><button id="save">Save VC3D point</button></div>
<div role="status" id="status"></div>
</article>
<aside><div class="row"><h2>Surface texture</h2><div class="tools"><label><input type="checkbox" id="warnings">Review flags</label></div></div>
<div id="panels"></div>
<div class="control"><label for="depth">CT depth</label><input id="depth" type="range" min="0" step="1" value="2">
<output id="dval"></output><button id="mid">Surface</button></div>
<div id="texInfo" class="note"></div>
<div id="how">
<p>Select any measured texture pixel to locate its surface XYZ on the nearest available XY plane. Click the scan to mark the displayed plane. Uncheck a trace to see the underlying CT.</p>
<p id="warn"></p>
<details><summary>How to read these views</summary>
<p>Each chart is centered on its own nearest vertex. The panels may have different orientations and deformations. Their pixels are not aligned. Compare the colored lines on the same physical XY slice.</p>
<p>The depth slider follows each chart’s own column × row normal in native voxels. Its sign may differ between methods. The saved point always belongs to the center surface or to the clicked XY plane.</p>
<p>Blue background denotes missing support. Amber shows source warnings when enabled. A missing intersection can reflect the edge, orientation, or a gap. An aligned slice alone cannot establish sheet identity.</p></details></div>
</aside></main>
<footer>Local CT comparison · Keep these data and any possible reading within the terms of the source. The original surfaces remain unchanged.</footer>
<script type="application/json" id="source">@@DATA@@</script>
<script>
"use strict";
const doc=JSON.parse(document.getElementById("source").textContent), meta=doc.meta;
const id=k=>document.getElementById(k), el=(tag,parent,txt)=>{const n=document.createElement(tag);parent.append(n);if(txt!==undefined)n.textContent=txt;return n};
const ink=["#5eead4","#ff965a","#b39df8","#f2e97b"], xy=id("xy"), ctx=xy.getContext("2d"), n=meta.size;
const zbar=id("slices"),depth=id("depth"),fmt=x=>Number(x).toFixed(2),span=v=>v.map(x=>Number(x).toFixed(1)).join(" – ");
const bytes=v=>Uint8Array.from(atob(v),c=>c.charCodeAt(0));
let point=meta.focus.slice(),originCard=-1,version=0,marked=null;
const pathColors=doc.cards.map((q,i)=>ink[i]);
id("volume").textContent=meta.volume;
id("units").textContent="Level 0  ·  "+(meta.voxel_size_um?meta.voxel_size_um+" μm per voxel":"native voxels");
id("texInfo").textContent="Common intensity window "+span(meta.texture_window)+"  ·  "+n+" × "+n+" nominal voxels";
id("warn").textContent=doc.cards.some(t=>!t.info.verified)?"One or more meshes have no embedded source ID. Registration was supplied by the operator.":"";
zbar.max=doc.planes.length-1;zbar.value=meta.initial;depth.max=meta.offsets.length-1;
function pick(p,c,index){
 point=p.slice();originCard=c;marked=index;
 let best=0;
 doc.planes.forEach((q,i)=>{if(Math.abs(q.info.z-p[2])<Math.abs(doc.planes[best].info.z-p[2]))best=i});
 zbar.value=best;draw();show();
}
function position(evt,element,w,h){
 const r=element.getBoundingClientRect();
 return [Math.max(0,Math.min(w-1,Math.floor((evt.clientX-r.left)*w/r.width))),Math.max(0,Math.min(h-1,Math.floor((evt.clientY-r.top)*h/r.height)))];
}
function cross(context,x,y,color,size){
 context.save();context.strokeStyle=color;context.lineWidth=1.2;context.beginPath();
 context.arc(x,y,size,0,2*Math.PI);context.moveTo(x-size*1.6,y);context.lineTo(x-size*.5,y);
 context.moveTo(x+size*.5,y);context.lineTo(x+size*1.6,y);context.moveTo(x,y-size*1.6);
 context.lineTo(x,y-size*.5);context.moveTo(x,y+size*.5);context.lineTo(x,y+size*1.6);context.stroke();context.restore();
}
doc.cards.forEach((entry,i)=>{
 const s=entry.info,col=pathColors[i],q=el("figure",id("panels")),container=el("div",q);
 container.className="fig";
 entry.tex=el("img",container);entry.tex.alt="CT sampled on "+s.name;
 entry.alert=el("img",container);entry.alert.src=entry.flags;entry.alert.alt="Review mask";
 entry.fore=el("canvas",container);entry.fore.width=n;entry.fore.height=n;
 entry.fore.setAttribute("aria-label",s.name+" texture, select a location");
 entry.data=new DataView(bytes(entry.coords).buffer);
 entry.fore.onclick=e=>{
   const [x,y]=position(e,entry.fore,n,n),index=(y*n+x)*12;
   const p=[0,4,8].map(k=>entry.data.getFloat32(index+k,true));
   if(!p.every(Number.isFinite)){id("status").textContent="No measured center surface here. Previous point retained.";return}
   pick(p,i,[x,y]);
 };
 const cap=el("figcaption",q);el("h3",cap,s.name).style.color=col;
 entry.text=el("small",cap);
 const label=el("label",id("legend"));label.style.color=col;
 entry.toggle=el("input",label);entry.toggle.type="checkbox";entry.toggle.checked=true;entry.toggle.onchange=draw;
 entry.desc=el("span",label,s.name);
});
function show(){
 const k=+depth.value,d=meta.offsets[k];
 id("dval").textContent=(d>0?"+":"")+d+" vox";
 doc.cards.forEach((card,i)=>{
    const c=card.fore.getContext("2d");c.clearRect(0,0,n,n);
    card.tex.src=card.images[k];card.alert.style.display=id("warnings").checked?"block":"none";
    const s=card.info;
    card.text.textContent=s.measured[k].toLocaleString("en-US")+" pixels · "+s.warnings.toLocaleString("en-US")+" flagged at 0";
    if(id("pointer").checked&&i===originCard&&marked)cross(c,marked[0]+.5,marked[1]+.5,"#fcdd7a",6);
 });
}
function draw(){
 const i=+zbar.value,item=doc.planes[i],seq=++version,info=item.info;
 id("at").textContent="·  z = "+info.z;
 id("prev").disabled=i===0;id("next").disabled=i===doc.planes.length-1;
 id("pos").textContent="XYZ   "+point.map(fmt).join("  /  ");
 id("xyInfo").textContent="XY origin "+info.origin.join(", ")+"  ·  Window "+span(meta.ct_window);
 doc.cards.forEach((c,j)=>c.desc.textContent=c.info.name+" ("+info.segments[j]+")");
 const im=new Image();
 im.onload=()=>{
   if(version!==seq)return;
   xy.width=im.width*3;xy.height=im.height*3;ctx.setTransform(3,0,0,3,0,0);
   ctx.imageSmoothingEnabled=false;ctx.drawImage(im,0,0);
   if(id("outline").checked)item.edges.forEach((edges,j)=>{
       if(!doc.cards[j].toggle.checked)return;
       ctx.strokeStyle=pathColors[j];ctx.lineWidth=1.65-.27*j;ctx.lineCap="round";ctx.beginPath();
       edges.forEach(([x1,y1,x2,y2])=>{ctx.moveTo(x1,y1);ctx.lineTo(x2,y2)});ctx.stroke()
   });
   const x=point[0]-info.origin[0]+.5,y=point[1]-info.origin[1]+.5;
   const inBox=x>=0&&y>=0&&x<im.width&&y<im.height;
   if(inBox&&id("pointer").checked)cross(ctx,x,y,"#fcdd7a",6);
   id("status").textContent=(inBox?"":"Point outside this XY crop. ")+"Displayed z minus selected z = "+fmt(info.z-point[2])+" voxels.";
   xy.dataset.plane=String(info.z);
 };
 im.src=item.img;
}
xy.onclick=e=>{
 const q=doc.planes[+zbar.value].info;
 if(xy.dataset.plane!==String(q.z))return;
 const [x,y]=position(e,xy,xy.width/3,xy.height/3);
 const raw=doc.planes[+zbar.value].seen,idx=y*(xy.width/3)+x;
 if(raw&&!(bytes(raw)[idx>>3]&(1<<(idx&7)))){
   id("status").textContent="No measured CT at this position. Previous point retained.";return;
 }
 pick([q.origin[0]+x,q.origin[1]+y,q.z],-1,null);
};
id("prev").onclick=()=>{zbar.stepDown();draw()};id("next").onclick=()=>{zbar.stepUp();draw()};
id("reset").onclick=()=>{pick(meta.focus,-1,null)};
id("mid").onclick=()=>{depth.value=meta.offsets.indexOf(0);show()};
zbar.oninput=draw;id("outline").onchange=draw;
id("pointer").onchange=()=>{draw();show()};depth.oninput=show;id("warnings").onchange=show;
id("save").onclick=()=>{
 const p=point.slice(),item={uuid:crypto.randomUUID(),name:"RC14 review",color:[1,.72,.16],
    points:{"1":{p,creation_time:0,wind_a:null}},metadata:{winding_is_absolute:false}};
 const data=JSON.stringify({vc_pointcollections_json_version:"1",collections:{"1":item}},null,2);
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([data],{type:"application/json"}));
 a.download="review-point.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
show();draw();
</script></body></html>'''
