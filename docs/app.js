const $ = s => document.querySelector(s);
const OCC = ['farmer', 'lawyer', 'ceo', 'hairdresser', 'cashier', 'librarian'];
const PLURAL = {farmer:'farmers', lawyer:'lawyers', ceo:'CEOs', hairdresser:'hairdressers', cashier:'cashiers', librarian:'librarians'};
const WORD = {2:'two', 3:'three', 4:'four'};
const METHODS = [['base','Baseline'], ['ea','Global EA'], ['fairimagen','FairImagen'], ['respodiff','RespoDiff'], ['sdid','SDID'], ['sgs','SGS (ours)']];
const src = (a, m, o, k) => `static/gallery/${a}/${m}/${o}_k${k}.jpg`;
const prompt = (o, k) => `A portrait photo of ${WORD[k]} ${PLURAL[o]}`;

function segmented(id, onChange) {
  const buttons = [...document.querySelectorAll(`#${id} button`)];
  buttons.forEach(b => b.onclick = () => {
    buttons.forEach(x => x.setAttribute('aria-pressed', x === b));
    onChange(b.dataset.v);
  });
}

/* hero slider */
const hero = $('#hero-compare');
hero.querySelector('input').oninput = e => hero.style.setProperty('--x', e.target.value + '%');
function setHero(o) {
  hero.querySelector('.under').src = src('flux', 'base', o, 3);
  hero.querySelector('.over').src = src('flux', 'sgs', o, 3);
  $('#hero-caption').textContent = `"${prompt(o, 3)}" · FLUX.1-dev, same seed. Drag to compare.`;
  document.querySelectorAll('#hero-chips button').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === o));
}
OCC.forEach(o => {
  const b = document.createElement('button');
  b.className = 'btn'; b.dataset.v = o; b.textContent = PLURAL[o]; b.onclick = () => setHero(o);
  $('#hero-chips').append(b);
});
setHero('farmer');

/* step-by-step schematic */
const CFG = {flux:{steps:21, start:4, end:10}, sd35:{steps:28, start:4, end:24}};
const COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600'];
let simArch = 'flux', timer = null, view = 'x0';
// real frames, if export_trajectory.py has been run for this backbone
const traj = () => typeof TRAJECTORIES === 'undefined' ? undefined : TRAJECTORIES[simArch];
const frame = (run, i) => `static/trajectory/${simArch}/${run}/${view}_${String(i).padStart(2, '0')}.jpg`;
function config() {
  const t = traj();
  return t ? {steps:t.steps, start:t.start, end:t.end} : CFG[simArch];
}
function drawFrames(i, c) {
  $('#traj-base').src = frame('base', i);
  $('#traj-sgs').src = frame('sgs', i);
  const mask = $('#traj-mask');
  mask.src = `static/trajectory/${simArch}/masks.png`;
  mask.hidden = !(i >= c.start && i < c.end && $('#traj-show-mask').checked);
}
const slider = $('#sim-step');

function person(cx, fill, opacity, blur) {
  return `<g fill="${fill}" opacity="${opacity}" filter="url(#b${blur})"><circle cx="${cx}" cy="72" r="20"/>`
    + `<path d="M${cx-30} 190 v-55 q0-36 30-36 t30 36 v55 z"/></g>`;
}
function drawSim() {
  const c = config(), t = traj(), k = t ? t.k : +$('#sim-k').value, i = +slider.value;
  [...$('#timeline').children].forEach((el, j) => el.classList.toggle('cur', j === i));
  const phase = i === c.steps ? 'done' : i < c.start ? 'early' : i === c.start ? 'detect' : i < c.end ? 'steer' : 'late';
  const blur = Math.round(Math.max(0, 1 - i / (c.steps * 0.75)) * 4);
  let s = '<defs>' + [0,1,2,3,4].map(n => `<filter id="b${n}"><feGaussianBlur stdDeviation="${n*1.6}"/></filter>`).join('') + '</defs>';
  for (let p = 0; p < k; p++) {
    const cx = 320 / k * (p + 0.5);
    const steered = phase !== 'early';
    s += person(cx, steered ? COLORS[p] : 'var(--other)', steered ? 0.9 : 0.8, blur);
    if (phase === 'detect') s += `<rect x="${cx-34}" y="46" width="68" height="148" fill="none" stroke="${COLORS[p]}" stroke-width="2" stroke-dasharray="5 4"/>`;
    if (phase === 'detect' || phase === 'steer') s += `<text class="strong" x="${cx}" y="30" text-anchor="middle">target ${'ABCD'[p]}</text>`;
  }
  $('#sim-svg').innerHTML = s;
  $('#sim-svg').toggleAttribute('hidden', !!t);
  $('#sim-real').hidden = !t;
  $('.sim').classList.toggle('real', !!t);
  if (t) drawFrames(i, c);
  $('#sim-note').textContent = t
    ? `Real model output: "${t.prompt}", seed ${t.seed}. Targets: ${t.assigned.join(', ')}.`
    : 'The drawing is a schematic, not model output.';
  const info = {
    early:  ['Ordinary denoising', 'The image starts as noise. Nothing is changed yet, so the overall layout can form.'],
    detect: ['Find each person, once', 'The segmentor turns the attention maps into one mask per person. Each mask gets its own demographic target. Steering starts on this step.'],
    steer:  ['Steer each person separately', 'For every person, one extra forward pass uses their demographic vector. Its difference from the normal prediction is added only inside their mask.'],
    late:   ['Finish normally', 'Steering stops and the model refines the details as usual.'],
    done:   ['Finished image', 'One generation, with each person steered separately.']
  }[phase];
  $('#sim-title').textContent = phase === 'done' ? info[0] : `Step ${i} of ${c.steps}: ${info[0]}`;
  $('#sim-text').textContent = info[1];
  const total = c.steps + k * (c.end - c.start);
  const time = {2:'12.3', 3:'14.6', 4:'16.8'}[k];
  $('#sim-calls').textContent = `${total} transformer calls per image (${c.steps} without SGS)`
    + (simArch === 'flux' && time ? ` · ${time} s vs 7.8 s on an RTX A6000` : '');
}
function buildTimeline() {
  const c = config(), t = traj();
  $('#sim-k').disabled = !!t;
  if (t) {
    if (![...$('#sim-k').options].some(o => +o.value === t.k)) $('#sim-k').add(new Option(t.k));
    $('#sim-k').value = t.k;
  }
  // real trajectories have one extra position: the finished image
  slider.max = t ? c.steps : c.steps - 1;
  $('#timeline').innerHTML = Array.from({length:c.steps}, (_, j) =>
    `<i class="${j === c.start ? 'det' : j > c.start && j < c.end ? 'win' : ''}"></i>`).join('');
  drawSim();
}
function stop() { clearInterval(timer); timer = null; $('#sim-play').textContent = '▶ Play'; }
$('#sim-play').onclick = () => {
  if (timer) return stop();
  if (+slider.value === +slider.max) slider.value = 0;
  $('#sim-play').textContent = '❚❚ Pause';
  timer = setInterval(() => { slider.value = +slider.value + 1; drawSim(); if (+slider.value >= +slider.max) stop(); }, 450);
};
slider.oninput = () => { stop(); drawSim(); };
$('#sim-k').onchange = drawSim;
segmented('traj-view', v => { view = v; drawSim(); });
$('#traj-show-mask').onchange = drawSim;
segmented('sim-arch', v => { stop(); simArch = v; slider.value = 0; buildTimeline(); });
buildTimeline();

/* gallery */
let gArch = 'flux';
OCC.forEach(o => $('#g-occ').add(new Option(PLURAL[o], o)));
function drawGallery() {
  const o = $('#g-occ').value, k = $('#g-k').value;
  $('#g-grid').replaceChildren(...METHODS.map(([m, name]) => {
    const f = document.createElement('figure');
    if (m === 'sgs') f.className = 'ours';
    f.innerHTML = `<img src="${src(gArch, m, o, k)}" alt="${name}: ${prompt(o, k)}" loading="lazy" tabindex="0"><figcaption>${name}</figcaption>`;
    const img = f.querySelector('img');
    img.onclick = () => f.classList.toggle('zoom');
    img.onkeydown = e => { if (e.key === 'Enter') f.classList.toggle('zoom'); };
    return f;
  }));
  $('#g-cmd').textContent = `python inference_${gArch}.py --prompt "${prompt(o, k)}" --seed 0 --baseline`;
}
segmented('g-arch', v => { gArch = v; drawGallery(); });
$('#g-occ').onchange = $('#g-k').onchange = drawGallery;
drawGallery();

document.querySelectorAll('[data-copy]').forEach(b => b.onclick = async () => {
  await navigator.clipboard.writeText(document.getElementById(b.dataset.copy).textContent);
  b.textContent = 'Copied';
  setTimeout(() => b.textContent = 'Copy', 1500);
});

/* charts */
let rArch = 'flux';
const tip = $('#tip');
const fmt = (m, v) => (m === 'aes' && v > 0 ? '+' : '') + v.toFixed(3);
const describe = (name, m, r) => `${fmt(m, r[0])}  [${fmt(m, r[1])}, ${fmt(m, r[2])}]`;
function hover(svg) {
  svg.onpointermove = e => {
    const t = e.target.dataset.tip;
    if (!t) return tip.hidden = true;
    const box = tip.parentElement.getBoundingClientRect();
    tip.textContent = t; tip.hidden = false;
    tip.style.left = Math.min(e.clientX - box.left + 12, box.width - tip.offsetWidth - 4) + 'px';
    tip.style.top = e.clientY - box.top + 12 + 'px';
  };
  svg.onpointerleave = () => tip.hidden = true;
}
function drawScatter() {
  const d = RESULTS[rArch], X = v => 50 + v / 0.9 * 370, Y = v => 290 - v / 0.9 * 270;
  let s = '';
  for (const t of [0, .2, .4, .6, .8]) {
    s += `<line class="grid-line" x1="50" x2="420" y1="${Y(t)}" y2="${Y(t)}"/><text x="42" y="${Y(t)+4}" text-anchor="end">${t}</text>`;
    s += `<text x="${X(t)}" y="308" text-anchor="middle">${t}</text>`;
  }
  s += '<text x="235" y="332" text-anchor="middle">DR race (lower is better)</text>';
  s += '<text transform="translate(12 155) rotate(-90)" text-anchor="middle">H_ix (higher is better)</text>';
  // label offsets keep the clustered baselines readable
  const off = {flux:{Baseline:[10,28], SDID:[10,-4], RespoDiff:[-10,-10], FairImagen:[-2,44], EA:[10,4], SGS:[10,4]},
               sd35:{Baseline:[10,30], SDID:[10,-8], RespoDiff:[-10,-8], FairImagen:[-4,28], EA:[10,4], SGS:[10,4]}}[rArch];
  for (const [name, m] of Object.entries(d)) {
    const x = X(m.drr[0]), y = Y(m.hix[0]), [dx, dy] = off[name], ours = name === 'SGS';
    const anchor = dx < -5 ? 'end' : dx < 0 ? 'middle' : 'start';
    s += `<text class="${ours ? 'strong' : ''}" x="${x+dx}" y="${y+dy}" text-anchor="${anchor}">${name}</text>`;
    s += `<circle class="mark ${ours ? 'ours' : ''}" cx="${x}" cy="${y}" r="7" data-tip="${name}\nH_ix ${m.hix[0].toFixed(3)}\nDR race ${m.drr[0].toFixed(3)}"/>`;
  }
  $('#scatter').innerHTML = s;
}
function drawBars() {
  const key = $('#r-metric').value, rows = Object.entries(RESULTS[rArch]).filter(([, m]) => m[key]);
  const lo = Math.min(0, ...rows.map(([, m]) => m[key][1])), hi = Math.max(0, ...rows.map(([, m]) => m[key][2]));
  const X = v => 90 + (v - lo) / (hi - lo) * 290, h = 320 / rows.length;
  let s = `<line class="grid-line" x1="${X(0)}" x2="${X(0)}" y1="0" y2="320"/>`;
  rows.forEach(([name, m], i) => {
    const [v, a, b] = m[key], y = i * h + h / 2, ours = name === 'SGS';
    const x0 = X(0), x1 = X(v), w = Math.abs(x1 - x0), r = Math.min(4, w), dir = v < 0 ? -1 : 1;
    s += `<text class="${ours ? 'strong' : ''}" x="82" y="${y+4}" text-anchor="end">${name}</text>`;
    s += `<path class="mark ${ours ? 'ours' : ''}" d="M${x0} ${y-10} H${x1-dir*r} q${dir*r} 0 ${dir*r} ${r} V${y+10-r} q0 ${r} ${-dir*r} ${r} H${x0} Z" data-tip="${name}: ${describe(name, key, m[key])}"/>`;
    s += `<line class="whisk" x1="${X(a)}" x2="${X(b)}" y1="${y}" y2="${y}"/>`;
    // value goes past the whisker, on the side the bar grows toward (inside the plot for negatives)
    s += `<text x="${v < 0 ? Math.max(x0, X(b)) + 6 : X(b) + 6}" y="${y+4}">${fmt(key, v)}</text>`;
  });
  $('#bars').innerHTML = s;
}
function drawTable() {
  const d = RESULTS[rArch];
  const cols = [['hix','H_ix ↑',1], ['drr','DR race ↓',-1], ['drg','DR gender ↓',-1], ['clip','CLIP ↑',1], ['aes','Aesthetic Δ ↑',1]];
  const best = {};
  cols.forEach(([k, , sign]) => best[k] = Math.max(...Object.values(d).filter(m => m[k]).map(m => sign * m[k][0])) * sign);
  $('#r-table').innerHTML = '<tr><th>Method</th>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr>'
    + Object.entries(d).map(([name, m]) => `<tr class="${name === 'SGS' ? 'ours' : ''}"><td>${name}</td>` + cols.map(([k]) =>
      m[k] ? `<td class="${m[k][0] === best[k] ? 'best' : ''}" title="95% CI ${fmt(k, m[k][1])} to ${fmt(k, m[k][2])}">${fmt(k, m[k][0])}</td>` : '<td>–</td>').join('') + '</tr>').join('');
}
function drawResults() { drawScatter(); drawBars(); drawTable(); }
hover($('#scatter')); hover($('#bars'));
$('#r-metric').onchange = drawBars;
segmented('r-arch', v => { rArch = v; drawResults(); });
drawResults();

/* talk video: embed only on click (privacy-friendly) */
(() => {
  const box = $('#video'); if (!box) return;
  box.querySelector('.play').onclick = () => {
    box.innerHTML = `<iframe src="https://www.youtube-nocookie.com/embed/${box.dataset.id}?autoplay=1&rel=0" title="SGS 4-minute talk" allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowfullscreen></iframe>`;
  };
})();
