"""Real-time Three.js bearing (needs internet access for the CDN script)."""
from pathlib import Path
import streamlit.components.v1 as components

LIB = (Path(__file__).parent / "three.min.js").read_text(encoding="utf-8")

HTML = """<div id=v style="height:__H__px;background:radial-gradient(circle,#FFFFFF,#EEF1F7);border-radius:18px;border:1px solid #DDE2EC"></div>
<div id=b style="text-align:center;font:13px sans-serif"></div>
<script>__LIB__</script><script>
const v=document.getElementById('v');
if(!window.THREE){v.innerHTML='<p style="color:#5B667A">3D view is unavailable in this browser.</p>'}else{
const W=v.clientWidth,H=__H__,S=new THREE.Scene(),cam=new THREE.PerspectiveCamera(38,W/H,.1,100);cam.position.z=11.8;
const R=new THREE.WebGLRenderer({antialias:true,alpha:true});R.setPixelRatio(Math.min(devicePixelRatio,2));R.setSize(W,H);v.appendChild(R.domElement);
const mat=()=>new THREE.MeshStandardMaterial({color:0xc9d1de,metalness:.55,roughness:.3});
const G=new THREE.Group(),spin=new THREE.Group(),m={Outer_Race:mat(),Inner_Race:mat(),Ball:mat()};S.add(G);G.add(spin);
function ring(a,b,k){const p=[[a,-.5],[b,-.5],[b,.5],[a,.5],[a,-.5]].map(q=>new THREE.Vector2(...q));
const g=new THREE.LatheGeometry(p,96).toNonIndexed();g.computeVertexNormals();const o=new THREE.Mesh(g,m[k]);o.rotation.x=Math.PI/2;return o}
G.add(ring(2.75,3.35,'Outer_Race'));const inner=ring(1.15,1.75,'Inner_Race');G.add(inner);
const key=new THREE.Mesh(new THREE.BoxGeometry(.18,.3,1.04),new THREE.MeshStandardMaterial({color:0x5B667A}));
for(let i=0;i<9;i++){const a=i/9*6.283,s=new THREE.Mesh(new THREE.SphereGeometry(.48,32,24),m.Ball);s.position.set(2.25*Math.cos(a),2.25*Math.sin(a),0);spin.add(s)}
for(const z of[-.42,.42]){const c=new THREE.Mesh(new THREE.TorusGeometry(2.25,.07,12,100),new THREE.MeshStandardMaterial({color:0x8d99ae,metalness:.7,roughness:.35}));c.position.z=z;spin.add(c)}
const hub=new THREE.Group();key.position.y=1.28;hub.add(key);G.add(hub);
S.add(new THREE.HemisphereLight(0xffffff,0x9aa3b5,.95));
[[0x9dbcff,-6,4,5],[0xc4b5fd,6,-3,5],[0xffffff,2,6,8]].forEach(l=>{const p=new THREE.PointLight(l[0],.6);p.position.set(l[1],l[2],l[3]);S.add(p)});
let sel='__F__';const names={Normal:'Healthy',Inner_Race:'Inner race',Outer_Race:'Outer race',Ball:'Rolling elements'},glow={Inner_Race:0x2563eb,Outer_Race:0x7c3aed,Ball:0xf59e0b};
if(__PICK__)for(const k in names){const t=document.createElement('button');t.textContent=names[k];t.style.cssText='margin:6px 3px;padding:6px 12px;background:#FFFFFF;color:#1B2437;border:1px solid #7257D6;border-radius:8px;cursor:pointer';t.onclick=()=>sel=k;b.appendChild(t)}
else b.innerHTML='<span style="color:#5B667A">'+(names[sel]||'No diagnosis yet')+'</span>';
const still=matchMedia('(prefers-reduced-motion: reduce)').matches,c=new THREE.Color();
(function f(){requestAnimationFrame(f);for(const k in m){c.set(sel===k?glow[k]:sel==='Normal'?0xa7d8bd:0xc9d1de);m[k].color.lerp(c,.08)}
if(!still){spin.rotation.z+=.006;hub.rotation.z+=.015}G.rotation.x=-.5;G.rotation.y=.35+Math.sin(Date.now()/2600)*.12;R.render(S,cam)})();}
</script>"""

def bearing(fault: str = "", height: int = 440, pick: bool = False) -> None:
    html = HTML.replace("__H__", str(height)).replace("__F__", fault).replace("__PICK__", str(int(pick))).replace("__LIB__", LIB)
    components.html(html, height=height + 50)
