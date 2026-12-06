const labels = ['negative','neutral','positive'];
const fmt = (v,d=3) => typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : 'N/A';
const pct = v => v == null ? 'N/A' : fmt(v*100,2)+'%';
const pp = v => v == null ? 'N/A' : fmt(v*100,2)+' pp';
const esc = v => String(v ?? 'N/A').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function bar(label,v,kind='',unit=pct) {
  return '<div class="bar-label"><span>'+esc(label)+'</span><strong>'+unit(v)+'</strong></div><div class="track"><div class="fill '+kind+'" style="width:'+Math.max(0,Math.min(100,(v??0)*100))+'%"></div></div>';
}
function signed(label,v,scale,kind='',unit=pct) {
 const w=v==null?0:Math.min(50,Math.abs(v)/scale*50);
 return '<div class="bar-label"><span>'+esc(label)+'</span><strong>'+unit(v)+'</strong></div><div class="signed"><div class="fill '+kind+'" style="left:'+(v<0?50-w:50)+'%;width:'+w+'%"></div></div>';
}
function stat(label,value){return '<div class="stat"><small>'+esc(label)+'</small><strong>'+esc(value)+'</strong></div>'}
function table(headers,rows,cls=''){return '<div class="scroll"><table class="'+cls+'"><thead><tr>'+headers.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function matrix(m){return table(['Actual / predicted',...labels],m.map((row,i)=>[labels[i],...row]),'matrix')}
