const $ = (id) => document.getElementById(id);
const kinds = ['reference', 'comparison'];
const selected = { reference: null, comparison: null };
const pending = { reference: null, comparison: null };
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
  pending[kind] = null;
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
  const preview = $('preview-' + kind);
  const url = URL.createObjectURL(file);
  previewURLs[kind] = url;
  pending[kind] = file;
  $(kind+'-info').textContent = 'Checking photo…';
  $('clear-' + kind).hidden = false;
  // Do not enable upload until the browser has validated dimensions locally.
  // The server independently checks file signature, size, dimensions and decode.
  const candidate = new Image();
  candidate.onload = () => {
    if (pending[kind] !== file || previewURLs[kind] !== url) return;
    const {naturalWidth: w, naturalHeight: h} = candidate;
    if (Math.min(w,h) < 64 || Math.max(w,h) > 4096 || w*h > 12_000_000) {
      clear(kind);
      message('Use a photo 64–4096 px per side and at most 12 megapixels.');
      return;
    }
    pending[kind] = null;
    selected[kind] = file;
    preview.src = url; preview.hidden = false;
    $('drop-' + kind).querySelector('.placeholder').hidden = true;
    $(kind+'-info').textContent = `${file.name} · ${(file.size/1024).toFixed(0)} KB`;
    updateButton();
  };
  candidate.onerror = () => {
    if (pending[kind] === file && previewURLs[kind] === url) {
      clear(kind);message('This photo cannot be displayed. Choose a valid JPEG or PNG.');
    }
  };
  candidate.src = url;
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
function resetAll() {
  for (const kind of kinds) clear(kind);
  $('consent').checked = false;
  updateButton();
}
$('reset').addEventListener('click', resetAll);
// Back/forward cache can retain both JS and DOM state after navigation. Clear
// previews, selected files, consent and results, including any pending reads.
window.addEventListener('pagehide', resetAll);
window.addEventListener('pageshow', (event) => { if (event.persisted) resetAll(); });

const encode = (file, signal) => new Promise((resolve,reject) => {
  const reader = new FileReader();
  const aborted = () => new DOMException('Canceled', 'AbortError');
  if (signal.aborted) { reject(aborted()); return; }
  const abort = () => reader.abort();
  const cleanup = () => signal.removeEventListener('abort', abort);
  signal.addEventListener('abort', abort, {once:true});
  reader.onerror = () => {cleanup();reject(new Error('Could not read the selected photo.'));};
  reader.onabort = () => {cleanup();reject(aborted());};
  reader.onload = () => {cleanup();resolve(String(reader.result).split(',', 2)[1]);};
  try { reader.readAsDataURL(file); } catch (error) {cleanup();reject(error);}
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
  const score = document.createElement('div'); score.className='score';score.textContent=data.cosine_similarity.toFixed(5);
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
    const [a,b] = await Promise.all([encode(reference,activeController.signal),encode(comparison,activeController.signal)]);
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
  updateGallery();
}
// Fixed synthetic gallery mode. No file picker, arbitrary image URL, data
// registration, or non-allowlisted query token is accepted in this mode.
const galleryAllowed = new Set(['variant-a','variant-b','variant-c','variant-d','challenging','held-out']);
let galleryReady = false, gallerySample = null, galleryPreviewReady = false,
    galleryRunning = false, galleryController = null, galleryGeneration = 0, galleryMetadataGeneration = 0, mode = 'pair';
const galleryOptions = new Map();
function galleryMessage(text) {
  $('gallery-feedback').textContent = text;
  $('gallery-feedback').hidden = !text;
}
function galleryEmpty() {
  const panel = document.createElement('div'); panel.className='empty-state';
  const icon=document.createElement('div');icon.className='scanner';icon.textContent='◎';icon.setAttribute('aria-hidden','true');
  const copy=document.createElement('div'),h=document.createElement('h3'),p=document.createElement('p');
  h.textContent='Choose a fictional example';p.textContent='Only an accepted synthetic candidate reveals its fictional ID.';
  copy.append(h,p);panel.append(icon,copy);$('gallery-result').replaceChildren(panel);
}
function updateGallery() {
  $('gallery-query').disabled = !galleryReady;
  $('gallery-lookup').disabled = !(mode==='gallery' && ready && galleryReady && gallerySample && galleryPreviewReady && $('gallery-consent').checked && !galleryRunning);
  $('gallery-lookup').firstChild.textContent=galleryRunning?'Searching… ':'Search fictional gallery ';
}
function invalidateGallery() {
  galleryGeneration++;galleryController?.abort();galleryController=null;galleryRunning=false;
  galleryEmpty();galleryMessage('');updateGallery();
}
function resetGallery() {
  gallerySample=null;galleryPreviewReady=false;
  $('gallery-query').value='';$('gallery-consent').checked=false;
  const img=$('gallery-image');img.onload=null;img.onerror=null;img.removeAttribute('src');img.hidden=true;
  $('gallery-image-placeholder').hidden=false;
  invalidateGallery();
}
async function refreshGallery() {
  const version=++galleryMetadataGeneration;
  try {
    const res=await fetch('/api/gallery',{cache:'no-store'});
    const data=await res.json();
    if(version!==galleryMetadataGeneration || mode!=='gallery')return;
    galleryReady=res.ok && data.ready===true && data.reference_count===4 && Array.isArray(data.queries) && data.queries.length===galleryAllowed.size
      && data.queries.every(entry=>galleryAllowed.has(entry.token) && entry.preview==='/api/gallery/query/'+entry.token && typeof entry.title==='string')
      && new Set(data.queries.map(entry=>entry.token)).size===galleryAllowed.size;
    galleryOptions.clear();
    const first=document.createElement('option');first.value='';first.textContent='Select a fictional sample';
    $('gallery-query').replaceChildren(first);
    if (galleryReady) {
      for(const entry of data.queries) {
        galleryOptions.set(entry.token,entry);const opt=document.createElement('option');opt.value=entry.token;opt.textContent=entry.title;$('gallery-query').append(opt);
      }
      $('gallery-count').textContent='4 ENROLLED FICTIONAL IDs · 6 QUERY EXAMPLES';
      $('gallery-setup').textContent='Local fictional index ready · Downloaded, checksum-verified crop sample';
      $('gallery-setup').className='gallery-setup gallery-ready';
    } else throw new Error('Gallery unavailable.');
  } catch {
    if(version!==galleryMetadataGeneration || mode!=='gallery')return;
    galleryReady=false;galleryOptions.clear();
    $('gallery-count').textContent='0 ENROLLED FICTIONAL IDs';
    $('gallery-setup').textContent='Optional gallery not installed. Run python -m pip install -r requirements-gallery.txt, then python scripts/setup_gallery.py --download-public, and restart FacePair.';
    $('gallery-setup').className='gallery-setup';
  }
  resetGallery();updateGallery();
}
function chooseMode(selectedMode) {
  galleryMetadataGeneration++;
  mode=selectedMode;resetAll();resetGallery();
  $('pair-mode').hidden=mode!=='pair';$('gallery-mode').hidden=mode!=='gallery';
  $('mode-pair').setAttribute('aria-pressed',String(mode==='pair'));$('mode-gallery').setAttribute('aria-pressed',String(mode==='gallery'));
  if(mode==='gallery') refreshGallery();
}
$('mode-pair').addEventListener('click',()=>chooseMode('pair'));
$('mode-gallery').addEventListener('click',()=>chooseMode('gallery'));
$('gallery-reset').addEventListener('click',resetGallery);
$('gallery-query').addEventListener('change',()=>{
  const token=$('gallery-query').value;
  resetGallery();
  if(!galleryOptions.has(token)) return;
  gallerySample=token;$('gallery-query').value=token;
  const img=$('gallery-image');
  img.onload=()=>{
    if(gallerySample!==token||mode!=='gallery')return;
    galleryPreviewReady=true;img.hidden=false;$('gallery-image-placeholder').hidden=true;updateGallery();
  };
  img.onerror=()=>{
    if(gallerySample!==token)return;
    resetGallery();galleryMessage('The fixed fictional crop could not be loaded. Verify the local gallery setup.');
  };
  img.src=galleryOptions.get(token).preview;
  updateGallery();
});
$('gallery-consent').addEventListener('change',()=>{if(!$('gallery-consent').checked)invalidateGallery();updateGallery();});
window.addEventListener('pagehide',resetGallery);
window.addEventListener('pageshow',event=>{if(event.persisted)resetGallery();});

function renderGallery(data) {
  const outcomes={
    gallery_match:['Fictional candidate accepted','Above the illustrative score and top-two margin thresholds. This is similarity evidence for a fictional dataset label only.'],
    unknown:['Unknown fictional sample','No reference score clears the lower gallery threshold. No fictional ID is returned.'],
    uncertain:['Uncertain fictional comparison','The best score or its margin is insufficient for an illustrative match. No fictional ID is returned.']
  };
  if(!Object.hasOwn(outcomes,data.outcome)||![data.cosine_similarity,data.second_score,data.margin].every(Number.isFinite)
     ||(data.outcome==='gallery_match'?typeof data.fictional_id!=='string'||!/^id\d{4}$/.test(data.fictional_id):data.fictional_id!==null))
    throw new Error('Unexpected fictional gallery response.');
  const panel=document.createElement('div');panel.className='result-panel '+data.outcome;
  const a=document.createElement('div'),label=document.createElement('div'),h=document.createElement('h3'),p=document.createElement('p');
  label.className='result-label';label.textContent=data.outcome.replace('gallery_','').replace('_',' ');
  h.textContent=data.outcome==='gallery_match'?outcomes[data.outcome][0]+': '+data.fictional_id:outcomes[data.outcome][0];
  p.textContent=outcomes[data.outcome][1];a.append(label,h,p);
  const b=document.createElement('div'),meta=document.createElement('div');meta.className='score-meta';meta.textContent='Cosine similarity · not a probability';
  const figures=document.createElement('div');figures.className='gallery-figures';
  for(const [title,value] of [['Best',data.cosine_similarity],['Second',data.second_score],['Margin',data.margin]]) {
    const f=document.createElement('div'),n=document.createElement('b'),caption=document.createElement('small');
    n.textContent=value.toFixed(5);caption.textContent=title;f.append(n,caption);figures.append(f);
  }
  const notes=document.createElement('p');notes.textContent='Unknown ≤ 0.35 · Match ≥ 0.60 with margin ≥ 0.12 · Otherwise uncertain. Illustrative only.';
  b.append(meta,figures,notes);panel.append(a,b);$('gallery-result').replaceChildren(panel);
}
$('gallery-lookup').addEventListener('click',async()=>{
  if($('gallery-lookup').disabled)return;
  const current=++galleryGeneration,token=gallerySample,active=new AbortController();
  galleryController=active;galleryRunning=true;galleryMessage('');galleryEmpty();updateGallery();
  try {
    const response=await fetch('/api/gallery/lookup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({consent:true,query:token}),signal:active.signal,cache:'no-store'});
    const data=await response.json();
    if(current!==galleryGeneration || mode!=='gallery')return;
    if(!response.ok)throw new Error(data.message||'Fictional comparison failed.');
    renderGallery(data);
  } catch(error) {
    if(current===galleryGeneration && error.name!=='AbortError')galleryMessage(error.message||'Fictional comparison failed.');
  } finally {
    if(current===galleryGeneration){galleryController=null;galleryRunning=false;updateGallery();}
  }
});

checkHealth();
setInterval(checkHealth,15_000);
