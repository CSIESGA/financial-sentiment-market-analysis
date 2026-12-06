fetch('/openapi.json').then(r=>r.json()).then(spec=>{
const root=document.getElementById('routes');
for(const [path,methods] of Object.entries(spec.paths)){
 for(const [method,op] of Object.entries(methods)){
 const card=document.createElement('article');card.className='panel';
 const title=document.createElement('h3');title.textContent=method.toUpperCase()+' '+path;card.append(title);
 const detail=document.createElement('p');detail.textContent=op.summary;card.append(detail);
 const input=document.createElement('textarea');input.rows=3;input.value=JSON.stringify({text:'The company raised revenue guidance.',model:'a'},null,2);
 if(method==='post'){input.setAttribute('aria-label','JSON request body');card.append(input)}
 const button=document.createElement('button');button.textContent='Try request';card.append(button);
 const out=document.createElement('pre');out.style.whiteSpace='pre-wrap';out.style.overflowWrap='anywhere';card.append(out);
 button.onclick=async()=>{button.disabled=true;out.textContent='Loading…';try{const r=await fetch(path,method==='post'?{method:'POST',headers:{'Content-Type':'application/json'},body:input.value}:{});out.textContent=r.status+'\n'+JSON.stringify(await r.json(),null,2)}catch(e){out.textContent=e.message}finally{button.disabled=false}};
 root.append(card);
 }
}
}).catch(e=>document.getElementById('routes').textContent=e.message);