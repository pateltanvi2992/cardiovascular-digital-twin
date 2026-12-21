const element = id => document.getElementById(id);
const canvas = element('chart');
const metric = element('metric');
const day = element('day');
const horizon = element('horizon');

function render() {
  const count = Number(day.value);
  const future = parseInt(horizon.value, 10);
  const rows = series[metric.selectedIndex].slice(0, count);
  const unit = metric.selectedIndex === 2 ? 'bpm' : 'mmHg';
  const [reading, , level, slope] = rows.at(-1);
  const forecast = Array.from({length:future + 1}, (_,i) => level + slope*i);
  element('dayLabel').textContent = count;
  element('values').innerHTML = [
    ['Latest reading',reading], ['Twin estimate',level], ['Day '+(count+future)+' forecast',forecast.at(-1)]
  ].map(([label,v]) => '<div><small>'+label+'</small><b>'+v.toFixed(1)+' '+unit+'</b></div>').join('');
  const error = column => (rows.reduce((sum,r) => sum + Math.abs(r[column]-r[1]),0)/count).toFixed(2);
  element('errors').textContent = 'Mean absolute error through day '+count+' compared with simulated truth • Twin '+error(2)+' '+unit+' · Readings '+error(0)+' '+unit;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width*scale;
  canvas.height = height*scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale,scale);
  ctx.font = '13px system-ui';
  const points = rows.flatMap(r => r.slice(0,3)).concat(forecast);
  const low = Math.floor((Math.min(...points)-2)/5)*5;
  const high = Math.ceil((Math.max(...points)+2)/5)*5;
  const x = i => 40 + i*(width-72)/(count+future-1);
  const y = v => 18 + (high-v)*(height-60)/(high-low);
  ctx.fillStyle = '#ffca730b';
  ctx.fillRect(x(count-1),18,x(count+future-1)-x(count-1),height-60);
  ctx.fillStyle = '#bbcde0';
  for(let i=0;i<=5;i++){
    const v = low+(high-low)*i/5;
    ctx.fillText(v.toFixed(0),4,y(v)+4);
    ctx.fillStyle='#304763';
    ctx.fillRect(40,y(v),width-72,1);
    ctx.fillStyle='#bbcde0';
  }
  ctx.textAlign='center';
  const ticks=[0,count-1,count+future-1];
  if(x(ticks[2])-x(ticks[1])<55) ticks.splice(1,1);
  if(x(ticks[1])-x(0)>180) ticks.splice(1,0,Math.floor(count/2));
  for(const i of ticks) ctx.fillText('Day '+(i+1),x(i),height-14);
  ctx.fillStyle='#acc7ee';
  rows.forEach((r,i)=>{ctx.beginPath();ctx.arc(x(i),y(r[0]),2.4,0,2*Math.PI);ctx.fill();});
  function line(values,start,color,dash=[]){
    ctx.beginPath();
    ctx.strokeStyle=color;
    ctx.lineWidth=2.5;
    ctx.setLineDash(dash);
    values.forEach((v,i)=>ctx.lineTo(x(start+i),y(v)));
    ctx.stroke();
  }
  line(rows.map(r=>r[1]),0,'#c7afff');
  line(rows.map(r=>r[2]),0,'#61ead6');
  line(forecast,count-1,'#ffca73',[6,4]);
}
for(const input of [metric,day,horizon]) input.oninput=render;
element('reset').onclick=()=>{metric.selectedIndex=0;day.value=75;horizon.selectedIndex=2;render();};
window.onresize=render;
render();
