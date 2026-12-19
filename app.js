'use strict';
const element = id => document.getElementById(id);
const SVG_NS = 'http://www.w3.org/2000/svg';
const ARM_STYLES = [
  {name:'U1', output:'u-value', color:'#78b8f4', width:4, dash:''},
  {name:'P', output:'p-value', color:'#c6e4a0', width:2, dash:'6 5'},
  {name:'R', output:'r-value', color:'#f5a279', width:2, dash:''}
];
let selectedCase = CASES[1];
let animation = null;
let coordinates = null;

function svgNode(tag, attributes, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key,value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
function stopAnimation() {
  if (animation !== null) clearInterval(animation);
  animation = null;
  element('play').textContent = '▶ Play';
  element('play').setAttribute('aria-label','Play the observed trajectory');
}
function drawSelectedStep() {
  const step = Number(element('step').value);
  element('step-label').textContent = step;
  element('cursor').setAttribute('x1', coordinates.x(step));
  element('cursor').setAttribute('x2', coordinates.x(step));
  element('dots').replaceChildren();
  for (const arm of ARM_STYLES) {
    const row = selectedCase.trajectories[arm.name].find(item => item.step === step);
    element(arm.output).textContent = row.x.toPrecision(12) + ' m';
    element('dots').append(svgNode('circle', {
      cx:coordinates.x(step), cy:coordinates.y(row.x), r:4,
      fill:arm.color, stroke:'#142b36', 'stroke-width':1
    }));
  }
}
function drawTrajectories() {
  const values = Object.values(selectedCase.trajectories).flat().map(row => row.x);
  const minimum = Math.min(...values), maximum = Math.max(...values);
  const padding = (maximum - minimum || .01) * .12;
  const lower = minimum - padding, upper = maximum + padding;
  const narrow = window.innerWidth <= 620;
  const left = narrow ? 180 : 70;
  const plotHeight = narrow ? 195 : 220;
  coordinates = {x:step => left + step / 64 * (930-left), y:value => 255 - (value - lower) / (upper - lower) * plotHeight};
  const axes = document.querySelectorAll('#plot .axis-label');
  axes[1].setAttribute('x', narrow ? 650 : 875);
  axes[1].setAttribute('y', narrow ? 328 : 296);
  element('plot').setAttribute('viewBox', narrow ? '0 0 1000 350' : '0 0 1000 310');
  const grid = element('grid'); grid.replaceChildren();
  for (let index=0; index<5; index++) {
    const value = lower + (upper-lower)*index/4, y = coordinates.y(value);
    grid.append(svgNode('line',{x1:left,x2:930,y1:y,y2:y,stroke:'#314b56'}),
      svgNode('text',{x:left-12,y:y+4,'text-anchor':'end',class:'tick'},value.toFixed(4)));
  }
  for (const step of [0,8,16,32,48,64])
    grid.append(svgNode('text',{x:coordinates.x(step),y:279,'text-anchor':'middle',class:'tick'},step));
  for (const cut of selectedCase.schedule)
    grid.append(svgNode('line',{x1:coordinates.x(cut),x2:coordinates.x(cut),y1:28,y2:258,stroke:'#9ebea1','stroke-dasharray':'3 6'}));
  const curves = element('curves'); curves.replaceChildren();
  for (const arm of ARM_STYLES) {
    const points = selectedCase.trajectories[arm.name].map(row => `${coordinates.x(row.step)},${coordinates.y(row.x)}`).join(' ');
    curves.append(svgNode('polyline',{points,fill:'none',stroke:arm.color,'stroke-width':arm.width,'stroke-dasharray':arm.dash,'stroke-linejoin':'round'}));
  }
}
function showContrasts() {
  const container = element('contrasts'); container.replaceChildren();
  for (const pair of ['U1-U2','U1-O','U-P','P-R','U-R']) {
    const tile = document.createElement('div');
    const label = document.createElement('span');
    const value = document.createElement('strong');
    label.textContent = pair === 'U1-U2' ? 'Baseline check' : pair === 'U1-O' ? 'Observer check' : pair;
    const status = selectedCase.contrasts[pair];
    value.textContent = status === 'equivalent' ? 'Agrees' : status === 'difference' ? 'Differs' : 'Inconclusive';
    if (status !== 'equivalent') value.className = 'diff';
    tile.append(label,value);container.append(tile);
  }
}
function selectCase(index) {
  stopAnimation(); selectedCase = CASES[index];
  for (const [number,id] of [[0,'clean-button'],[1,'fault-button']]) {
    element(id).classList.toggle('selected',number===index);
    element(id).setAttribute('aria-pressed',String(number===index));
  }
  const hasDifference = selectedCase.status !== 'equivalent_under_contract';
  element('case-verdict').textContent = hasDifference ? 'Restore-path difference observed' : 'Equivalent under the declared contract';
  element('case-explanation').textContent = hasDifference ? 'One cached Box–Muller variate is deliberately omitted when restoring.' : 'The complete random generator state and cached variate are restored.';
  document.querySelector('.status-dot').style.background = hasDifference ? '#f5a279' : '#c6e4a0';
  element('cut-step').textContent = selectedCase.schedule.join(', ');
  element('work-count').textContent = `${selectedCase.metrics.simulated_steps} completed steps · ${selectedCase.metrics.process_starts} process starts`;
  element('full-report').setAttribute('href',`reports/${selectedCase.id}.html`);
  element('raw-case').setAttribute('href',`${selectedCase.id}-evidence.tar.gz`);
  const witness = selectedCase.witness;
  element('first-witness').textContent = witness
    ? `Step ${witness.key[0]} · ${witness.field} · P=${witness.left} · R=${witness.right}`
    : 'No mismatch in the selected numeric fields, cadence or output contract.';
  showContrasts();drawTrajectories();element('step').value=0;drawSelectedStep();
}
element('clean-button').addEventListener('click',()=>selectCase(0));
element('fault-button').addEventListener('click',()=>selectCase(1));
element('step').addEventListener('input',()=>{stopAnimation();drawSelectedStep();});
element('play').addEventListener('click',()=>{
  if (animation !== null) {stopAnimation();return;}
  if (Number(element('step').value)===64) element('step').value=0;
  element('play').textContent='Ⅱ Pause';element('play').setAttribute('aria-label','Pause the observed trajectory');
  animation=setInterval(()=>{
    const next=Math.min(64,Number(element('step').value)+1);
    element('step').value=next;drawSelectedStep();
    if(next===64)stopAnimation();
  },90);
});
window.addEventListener('resize',()=>{drawTrajectories();drawSelectedStep();});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopAnimation();});
selectCase(1);
