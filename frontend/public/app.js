const $ = (id) => document.getElementById(id);
const kinds = ['reference', 'comparison'];
const selected = { reference: null, comparison: null };
const previewURLs = { reference: null, comparison: null };
const maxBytes = 6 * 1024 * 1024;
let ready = false, running = false, controller = null, generation = 0;

function updateButton() {
  $('verify').disabled = !(ready && !running && selected.reference && selected.comparison && $('consent').checked);
  $('verify').firstChild.textContent = running ? 'Comparing… ' : 'Compare photos ';
}

const emptyResult = () => {
  const div = document.createElement('div');
  div.className = 'empty-state';
  const icon = document.createElement('div'); icon.className = 'scanner'; icon.textContent = '◎'; icon.setAttribute('aria-hidden', 'true');
  const copy = document.createElement('div'); const h = document.createElement('h3'); h.textContent = 'Ready when you are';
  const p = document.createElement('p'); p.textContent = 'Select both images and confirm consent to run a local comparison.';
  copy.append(h,p); div.append(icon,copy); $('result-content').replaceChildren(div);
};

function message(text) {
  $('feedback').textContent = text;
  $('feedback').hidden = !text;
}

function invalidate() {
  generation++;
  controller?.abort();
  controller = null;
  running = false;
  emptyResult();
  message('');
  updateButton();
}
function clear(kind) {
  selected[kind] = null;
  $('consent').checked = false;
  if (previewURLs[kind]) URL.revokeObjectURL(previewURLs[kind]);
  previewURLs[kind] = null;
  $(kind).value = '';
  const img = $('preview-' + kind);
  img.removeAttribute('src'); img.hidden = true;
  $('drop-' + kind).querySelector('.placeholder').hidden = false;
  $(kind + '-info').textContent = 'No photo selected';
  $('clear-' + kind).hidden = true;
  invalidate();
}
function changeFile(kind, file) {
  clear(kind);
  if (!file) return;
  if (!['image/jpeg','image/png'].includes(file.type) || !file.size || file.size > maxBytes) {
    message('Choose a non-empty JPEG or PNG file up to 6 MiB.');
    return;
  }
  selected[kind] = file;
  const preview = $('preview-' + kind);
  previewURLs[kind] = URL.createObjectURL(file);
  preview.src = previewURLs[kind]; preview.hidden = false;
  $('drop-' + kind).querySelector('.placeholder').hidden = true;
  $(kind+'-info').textContent = `${file.name} · ${(file.size/1024).toFixed(0)} KB`;
  $('clear-' + kind).hidden = false;
  preview.onerror = () => { if (selected[kind] === file) {clear(kind);message('This photo cannot be displayed. Choose a valid JPEG or PNG.');} };
  updateButton();
}

for (const kind of kinds) {
  const input = $(kind), zone = $('drop-' + kind);
  input.addEventListener('change', () => changeFile(kind,input.files[0]));
  zone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {event.preventDefault();input.click();}
  });
  zone.addEventListener('dragover', (event) => {event.preventDefault();zone.classList.add('dragging');});
  zone.addEventListener('dragleave', () => zone.classList.remove('dragging'));
  zone.addEventListener('drop', (event) => {
    event.preventDefault();zone.classList.remove('dragging');
    if (event.dataTransfer.files.length !== 1) {message('Select exactly one file per photo.');return;}
    changeFile(kind,event.dataTransfer.files[0]);
  });
  $('clear-'+kind).addEventListener('click',() => clear(kind));
}
$('consent').addEventListener('change', () => {if (!$('consent').checked) invalidate();updateButton();});
$('reset').addEventListener('click',() => {clear('reference');clear('comparison');$('consent').checked=false;updateButton();});
window.addEventListener('pagehide', () => {
  controller?.abort();
  for (const kind of kinds) if (previewURLs[kind]) URL.revokeObjectURL(previewURLs[kind]);
});

const encode = (file) => new Promise((resolve,reject) => {
  const reader = new FileReader();
  reader.onerror = () => reject(new Error('Could not read the selected photo.'));
  reader.onload = () => resolve(String(reader.result).split(',', 2)[1]);
  reader.readAsDataURL(file);
});

function render(data) {
  const outcomes = {
    match: ['Match-like similarity','The two embeddings are above the demo’s upper threshold. This does not establish identity.'],
    no_match: ['Below the match threshold','The two embeddings are below the demo’s lower threshold. This is not proof that the photos show different people.'],
    uncertain: ['Inconclusive comparison','The score falls in the illustrative gray zone. Use different, clearer voluntary photos if you choose to retry.']
  };
  if (!Object.hasOwn(outcomes,data.outcome) || !Number.isFinite(data.cosine_similarity)) throw new Error('Unexpected model response.');
  const panel = document.createElement('div'); panel.className = 'result-panel ' + data.outcome;
  const a = document.createElement('div'); const label = document.createElement('div'); label.className='result-label';label.textContent=data.outcome.replace('_',' ');
  const h = document.createElement('h3'); h.textContent=outcomes[data.outcome][0];
  const desc = document.createElement('p'); desc.textContent=outcomes[data.outcome][1];a.append(label,h,desc);
  const b = document.createElement('div'); const meta = document.createElement('div');meta.className='score-meta';meta.textContent='Cosine similarity · range −1 to 1';
  const score = document.createElement('div'); score.className='score';score.textContent=data.cosine_similarity.toFixed(3);
  const track = document.createElement('div');track.className='score-track';track.setAttribute('aria-hidden','true');track.append(...Array.from({length:3},()=>document.createElement('span')));
  const legend = document.createElement('div');legend.className='score-legend';
  for(const value of ['≤ 0.313: no match','Gray zone','≥ 0.413: match']) {const mark=document.createElement('span');mark.textContent=value;legend.append(mark);}
  b.append(meta,score,track,legend);panel.append(a,b);$('result-content').replaceChildren(panel);
}
$('verify').addEventListener('click',async () => {
  if ($('verify').disabled) return;
  const current = ++generation;
  const reference = selected.reference, comparison = selected.comparison;
  controller = new AbortController();
  const activeController = controller;
  running = true; message('');emptyResult();updateButton();
  try {
    const [a,b] = await Promise.all([encode(reference),encode(comparison)]);
    if (current !== generation) return;
    const response = await fetch('/api/verify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({consent:true,reference:a,comparison:b}),signal:activeController.signal,cache:'no-store'});
    const data = await response.json();
    if (current !== generation) return;
    if (!response.ok) throw new Error(data.message || 'Comparison could not be completed.');
    render(data);
  } catch (error) {
    if (current === generation && error.name !== 'AbortError') message(error.message || 'Comparison failed.');
  } finally {
    if (current === generation) {running=false;controller=null;updateButton();}
  }
});

async function checkHealth() {
  try {
    const res = await fetch('/health',{cache:'no-store'});
    const data = await res.json();
    ready = res.ok && data.ready === true;
  } catch {ready=false;}
  $('model-status').textContent = ready?'Local engine ready':'Local engine offline';
  $('status-dot').className = 'status-dot ' +(ready?'ready':'offline');
  updateButton();
}
checkHealth();
setInterval(checkHealth,15_000);
