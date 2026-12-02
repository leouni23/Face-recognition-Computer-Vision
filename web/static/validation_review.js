/* Validation review + metrics. Loaded after the page's inline script, which defines the
   shared globals FPS, GAP, VERDICT_META, esc, avg, mode, vtime. The player requests GLOBAL
   frame indices; the server maps them to the right video segment, so playback is seamless
   across segments without any change here. */

let sessionId = null, gallery = [], threshold = null;
let detections = [], cameras = [], curCam = null, segments = [];
let curIndex = 0, maxIndex = 0, t0ms = null;
// Evento scelto ESPLICITAMENTE (clic su una riga o sulla tabella tracce). Con un gruppo in scena
// più tracce coprono lo stesso frame: dedurre l'evento dal frame sceglierebbe sempre la stessa.
let selectedSeg = null, declaredN = 0;
let playTimer = null, detChart = null, cmcChart = null;
let noVideo = false;   // session recorded no footage → hide the frame player, review via timeline only
// Tracce ricostruite lato revisione (vuote finché non vengono costruite): servono solo alle
// sessioni multi-volto, dove `face_id` non identifica una persona.
let tracksInfo = null, ambiguousTracks = {}, useReviewStore = false;
// Riga dell'inventario di gruppo per questa sessione: regola di esclusione e proposta.
let sessionInv = null;

// ── Sessions ───────────────────────────────────────────────────────────────
function refreshSessions() {
  fetch('/api/validation/sessions').then(r => r.json()).then(list => {
    const sel = document.getElementById('session-sel');
    const keep = sel.value;
    sel.innerHTML = '<option value="">— scegli una sessione —</option>' +
      list.map(s => `<option value="${esc(s.session_id)}">${esc(s.session_id)} · ${esc(s.session_type || '')} · soglia ${s.threshold}</option>`).join('');
    if (keep) { sel.value = keep; }
    else if (list.length) { sel.value = list[0].session_id; loadSession(); }
  });
}

function loadSession() {
  stopPlay();
  sessionId = document.getElementById('session-sel').value || null;
  detections = []; segments = []; curIndex = 0; maxIndex = 0; t0ms = null; gallery = []; threshold = null;
  tracksInfo = null; ambiguousTracks = {}; useReviewStore = false; sessionInv = null;
  if (detChart) { detChart.destroy(); detChart = null; }
  if (cmcChart) { cmcChart.destroy(); cmcChart = null; }
  document.getElementById('metrics-out').classList.add('hidden');
  document.getElementById('metrics-note').textContent = '';
  document.getElementById('metrics-btn').disabled = !sessionId;
  document.getElementById('frame-img').removeAttribute('src');
  document.getElementById('sess-meta').textContent = '';
  if (!sessionId) return;
  Promise.all([
    fetch(`/api/validation/${encodeURIComponent(sessionId)}/session`).then(r => r.json()).catch(() => ({})),
    fetch(`/api/validation/${encodeURIComponent(sessionId)}/detections`).then(r => r.json()),
    fetch(`/api/validation/${encodeURIComponent(sessionId)}/tracks`).then(r => r.json()).catch(() => null),
    fetch(`/api/validation/${encodeURIComponent(sessionId)}/inventory`).then(r => r.json()).catch(() => null),
  ]).then(([manifest, dets, tracks, inv]) => {
    sessionInv = inv && inv.in_scope ? inv : null;
    gallery = manifest.enrolled || [];
    useReviewStore = !!manifest.campaign_id;
    declaredN = (manifest.subjects_full || []).length;
    tracksInfo = tracks && tracks.built ? tracks : null;
    ambiguousTracks = {};
    (tracksInfo ? tracksInfo.tracks : []).forEach(t => {
      if (t.ambiguous) ambiguousTracks[t.track_id] = t.ambiguous_reason || 'traccia ambigua';
    });
    threshold = manifest.threshold;
    noVideo = manifest.record_video === false;
    document.getElementById('player-block').classList.toggle('hidden', noVideo);
    document.getElementById('no-video-note').classList.toggle('hidden', !noVideo);
    document.getElementById('sess-meta').textContent =
      `${manifest.session_type || ''} · ${noVideo ? 'senza video' : 'video'} · ${gallery.length} iscritti · soglia ${threshold ?? '—'} · ${manifest.platform || ''}`;
    renderGtPanel(manifest);
    detections = dets;
    t0ms = dets.reduce((m, d) => Math.min(m, d.timestamp_ms ?? Infinity), Infinity);
    if (!isFinite(t0ms)) t0ms = null;
    cameras = [...new Set(dets.map(d => String(d.camera_id)))].sort();
    document.getElementById('cam-sel').innerHTML = cameras.map(c => `<option value="${esc(c)}">camera ${esc(c)}</option>`).join('');
    switchCamera();
    renderTrackBadge();
    renderTrackTable();
  });
}

// Quanti volti al massimo convivono in un fotogramma: sotto 2 il raggruppamento per face_id è
// già corretto (un volto per frame → face_id sempre 0) e non serve ricostruire niente.
function maxFacesPerFrame() {
  const perFrame = {};
  detections.forEach(d => {
    if (String(d.camera_id) !== String(curCam)) return;
    perFrame[d.frame_index] = (perFrame[d.frame_index] || 0) + 1;
  });
  return Object.values(perFrame).reduce((m, v) => Math.max(m, v), 0);
}

function renderTrackBadge() {
  const el = document.getElementById('track-badge');
  if (!el) return;
  const multi = maxFacesPerFrame() > 1;
  if (!multi && !tracksInfo && !sessionInv) { el.classList.add('hidden'); el.innerHTML = ''; return; }
  el.classList.remove('hidden');
  if (tracksInfo) {
    const amb = Object.keys(ambiguousTracks).length;
    el.className = 'rounded-xl border border-emerald-900/60 bg-emerald-950/30 p-2 text-[11px] text-emerald-300 flex flex-wrap items-center gap-2';
    el.innerHTML = `<span><b>Tracce ricostruite per sovrapposizione (IoU)</b> — ${tracksInfo.n_tracks} tracce`
      + (amb ? `, di cui <b>${amb} ambigue</b> (non etichettabili)` : '')
      + ` · costruite il ${esc((tracksInfo.built_at || '').replace('T', ' '))}`
      + (() => { const st = soundTrackTruths(); return st.length
          ? ` · <b class="${st.every(x => x.truth) ? 'text-emerald-200' : 'text-amber-300'}">tracce sane etichettate: ${st.filter(x => x.truth).length}/${st.length}</b>` : ''; })()
      + `</span>`
      + `<button class="ctrl text-[11px] ml-auto" onclick="buildTracks()">↻ Ricostruisci</button>`;
  } else if (!multi) {
    // Nell'ambito della regola (≥2 soggetti dichiarati) ma senza fotogrammi multi-volto: niente
    // da ricostruire, resta solo la riga dell'inventario.
    el.className = 'rounded-xl border border-gray-800 bg-gray-950 p-2 text-[11px] text-gray-400 flex flex-wrap items-center gap-2';
    el.innerHTML = `<span>Sessione con ${sessionInv ? sessionInv.declared.length : '≥2'} soggetti dichiarati, `
      + `nessun fotogramma con più volti.</span>`;
  } else {
    el.className = 'rounded-xl border border-amber-900/60 bg-amber-950/30 p-2 text-[11px] text-amber-300 flex flex-wrap items-center gap-2';
    el.innerHTML = `<span><b>Raggruppamento per face_id</b> (indice del volto nel fotogramma). `
      + `Questa sessione ha fino a ${maxFacesPerFrame()} volti insieme: con più persone in scena `
      + `l'ordine cambia fra fotogrammi, quindi una "traccia" può mescolare persone diverse. `
      + `Ricostruisci le tracce prima di assegnare la verità a terra.</span>`
      + `<button class="ctrl text-[11px] ml-auto" onclick="buildTracks()">⌁ Ricostruisci tracce</button>`;
  }
  renderInventoryLine();
}

// Regola di esclusione (sessioni con ≥2 soggetti dichiarati): mostra copertura, criterio e
// proposta. L'esclusione NON è automatica: il pulsante chiede conferma e registra il motivo.
function renderInventoryLine() {
  const el = document.getElementById('track-badge');
  if (!el || !sessionInv) return;
  const inv = sessionInv;
  const color = inv.proposal === 'da escludere' ? 'text-rose-300'
              : inv.proposal === 'da correggere' ? 'text-amber-300' : 'text-emerald-300';
  const cov = Math.round(100 * (inv.coverage || 0));
  let html = `<div class="w-full border-t border-gray-800/70 pt-1 mt-1 text-gray-400">`
    + `GT: <b>${esc(inv.gt_mode)}</b> · tracce sane ${inv.tracks_sound}/${inv.tracks} · `
    + `copertura <b>${cov}%</b> (soglia ${Math.round(100 * inv.min_coverage)}%) · `
    + `proposta: <b class="${color}">${esc(inv.proposal)}</b>`;
  if (inv.proposal === 'da correggere')
    html += ` — la verità a terra dichiarata a monte non corrisponde alla scena: le etichette che la `
         + `contraddicono vengono registrate come <b>correzioni a posteriori</b>, con motivo.`;
  if (inv.excluded)
    html += ` · <span class="text-gray-500">già esclusa: ${esc(inv.exclusion_reason || '')}</span>`;
  else if (inv.proposal === 'da escludere' && inv.proposed_reason)
    html += ` <button class="ctrl text-[11px] ml-2 text-rose-300" onclick="proposeGtExclusion()">`
         + `⊘ Proponi esclusione: GT non recuperabile</button>`;
  html += `</div>`;
  el.insertAdjacentHTML('beforeend', html);
}

function proposeGtExclusion() {
  if (!sessionInv || !sessionId) return;
  const reason = sessionInv.proposed_reason;
  const out = sessionInv.current_outcome ? Object.entries(sessionInv.current_outcome).map(([k, v]) => `${k} ${v}`).join(', ') : 'nessun evento';
  if (!confirm(`Escludere questa sessione dal calcolo quantitativo?\n\nMotivo registrato:\n${reason}\n\n`
             + `Esito che la sessione produce oggi: ${out}.\n`
             + `Il criterio è lo stesso per tutte le sessioni multi-soggetto, di entrambi i profili.`)) return;
  if (typeof excludeCurrentSession === 'function') excludeCurrentSession(sessionId, reason);
  setTimeout(loadSession, 400);
}

function buildTracks() {
  if (!sessionId) return;
  const el = document.getElementById('track-badge');
  if (el) el.innerHTML = '<span class="text-gray-400">Ricostruzione in corso…</span>';
  fetch(`/api/validation/${encodeURIComponent(sessionId)}/tracks`, { method: 'POST' })
    .then(r => r.json())
    .then(() => loadSession())
    .catch(() => alert('Errore nella ricostruzione delle tracce.'));
}

function switchCamera() {
  stopPlay();
  curCam = document.getElementById('cam-sel').value || cameras[0];
  const items = detections.map((d, i) => ({ d, i })).filter(({ d }) => String(d.camera_id) === String(curCam));
  maxIndex = items.reduce((m, { d }) => Math.max(m, d.frame_index), 0);
  document.getElementById('frame-slider').max = maxIndex;
  segments = buildSegments(items);
  selectedSeg = segments[0] || null;
  setFrame(segments.length ? segments[0].first : 0);
  renderTimeline();
  renderTrackTable();
  setupVideo();   // prova il player H.264 per questa camera (fallback ai frame JPEG)
}

// ── Events (one continuous appearance per person) ──────────────────────────────
// ATTENZIONE: `face_id` è l'indice del volto DENTRO il fotogramma, non una persona seguita nel
// tempo (core/validation.py lo assegna con enumerate). Con un solo soggetto in scena vale sempre
// 0 e non cambia nulla; con un gruppo l'ordine varia fra fotogrammi e raggruppare per face_id
// mescolerebbe persone diverse. Quando esistono tracce ricostruite (IoU, lato revisione) si
// raggruppa su quelle: `track_id` arriva già sovrapposto alle detection dal server.
function buildSegments(items) {
  const byFace = {};
  const key = it => (it.d.track_id != null ? 't' + it.d.track_id : 'f' + it.d.face_id);
  items.forEach(it => { (byFace[key(it)] = byFace[key(it)] || []).push(it); });
  const segs = [];
  Object.values(byFace).forEach(list => {
    list.sort((a, b) => a.d.frame_index - b.d.frame_index);
    let run = [list[0]];
    for (let k = 1; k < list.length; k++) {
      if (list[k].d.frame_index - run[run.length - 1].d.frame_index <= GAP) run.push(list[k]);
      else { segs.push(mkSeg(run)); run = [list[k]]; }
    }
    segs.push(mkSeg(run));
  });
  return segs.sort((a, b) => a.first - b.first || a.faceId - b.faceId);
}
function mkSeg(run) {
  const ds = run.map(r => r.d);
  const tid = ds[0].track_id ?? null;
  return {
    idxs: run.map(r => r.i), faceId: ds[0].face_id,
    trackId: tid, ambiguous: tid != null && !!ambiguousTracks[tid],
    ambiguousReason: tid != null ? (ambiguousTracks[tid] || null) : null,
    first: ds[0].frame_index, last: ds[ds.length - 1].frame_index, nFrames: ds.length,
    meanDist: avg(ds.map(d => d.raw_cosine_distance).filter(x => x != null)),
    pred: mode(ds.map(d => d.predicted_identity)),
    preset: mode(ds.map(d => d.preset_id).filter(Boolean)),
  };
}
function segTruth(seg) { for (const i of seg.idxs) if (detections[i].truth) return detections[i].truth; return null; }
function derivedVerdict(seg) {
  const t = segTruth(seg);
  if (!t) return null;
  const preds = seg.idxs.map(i => detections[i].predicted_person_id);
  if (t.non_mate) { const acc = preds.filter(p => p != null).length; return acc > preds.length - acc ? 'false_positive' : 'non_mate_correct'; }
  let correct = 0, swap = 0, miss = 0;
  preds.forEach(p => { if (p == null) miss++; else if (p === t.true_person_id) correct++; else swap++; });
  if (correct >= swap && correct >= miss) return 'mate_correct';
  return swap >= miss ? 'swap' : 'mate_miss';
}
function currentSegment() {
  if (selectedSeg && segments.includes(selectedSeg)
      && curIndex >= selectedSeg.first && curIndex <= selectedSeg.last) return selectedSeg;
  return segments.find(s => curIndex >= s.first && curIndex <= s.last)
      || segments.filter(s => s.first <= curIndex).slice(-1)[0] || segments[0] || null;
}

// ── Pannello "verità a terra dichiarata" ─────────────────────────────────────
// Il NOME della sessione la contiene già (soggetti + preset + profilo + provaN): lo mostro in
// evidenza accanto al riepilogo del manifest, così il verdetto si dà in pochi secondi.
function renderGtPanel(manifest) {
  const nameEl = document.getElementById('gt-session-name');
  const sumEl = document.getElementById('gt-summary');
  if (nameEl) nameEl.textContent = sessionId || '—';
  if (!sumEl) return;
  const subs = (manifest.subjects_full || []).map(s =>
    `${esc(s.label)} — ${esc(s.name || '?')}${s.person_id != null ? ' (#' + s.person_id + ')' : ''}`).join(', ');
  const perf = manifest.performance || {};
  const bits = [];
  if (subs) bits.push(`<b>soggetti dichiarati:</b> ${subs}`);
  else if (gallery.length) bits.push(`<b>iscritti:</b> ${gallery.map(g => esc(g.name)).join(', ')}`);
  if (manifest.campaign_name) bits.push(`validazione: ${esc(manifest.campaign_name)}`);
  bits.push(`soglia ${threshold ?? '—'}`);
  if (perf.model_pack) bits.push(`pack ${esc(perf.model_pack)}${perf.precision ? ' · ' + esc(perf.precision) : ''}`);
  if (manifest.profile) bits.push(`profilo ${esc(manifest.profile)}`);
  if (manifest.seating && manifest.seating.length) {
    bits.push(`<b>mappa posti:</b> ` + manifest.seating.map(p =>
      `${p.seat}:${esc(p.label || '?')}`).join(' · '));
  }
  sumEl.innerHTML = bits.join(' · ');
}

// ── H.264 player (transcodifica on-demand) ───────────────────────────────────
// I video registrati usano mp4v: i browser NON lo decodificano in <video>. Il server ne serve
// una versione H.264 (cache fuori dalla copia dati); se ffmpeg manca si ricade sui frame JPEG.
let useVideo = false, videoEl = null, syncingFromVideo = false;

function videoMode(on) {
  useVideo = !!on;
  const vw = document.getElementById('video-wrap');
  const fw = document.getElementById('frame-wrap');
  if (vw) vw.classList.toggle('hidden', !useVideo);
  if (fw) fw.classList.toggle('hidden', useVideo);
}

function setupVideo() {
  videoMode(false);
  const status = document.getElementById('video-status');
  if (status) { status.classList.add('hidden'); status.textContent = ''; }
  if (!sessionId || noVideo || curCam == null) return;
  fetch(`/api/review/video/${encodeURIComponent(sessionId)}/${encodeURIComponent(curCam)}/status`)
    .then(r => r.json()).then(st => {
      videoFirstFrame = Number.isFinite(st.first_frame) ? st.first_frame : 0;
      if (st.state === 'no_video') return;
      if (!st.ffmpeg) {
        if (status) {
          status.classList.remove('hidden');
          status.textContent = 'ffmpeg non disponibile: il video registrato (mp4v) non è riproducibile nel browser. '
            + 'Revisione con i frame decodificati lato server (↔ per scorrere). Installa ffmpeg per il player fluido.';
        }
        return;
      }
      if (status && !st.ready) {
        status.classList.remove('hidden');
        status.textContent = 'Conversione del video in H.264 in corso (solo la prima volta)…';
      }
      videoEl = document.getElementById('review-video');
      if (!videoEl) return;
      videoEl.onerror = () => {
        videoMode(false);
        if (status) { status.classList.remove('hidden'); status.textContent = 'Video non riproducibile: uso i frame decodificati.'; }
      };
      videoEl.onloadedmetadata = () => {
        videoMode(true);
        if (status) status.classList.add('hidden');
        videoEl.playbackRate = +(document.getElementById('play-rate') || {}).value || 1;
        setFrame(curIndex);
      };
      videoEl.ontimeupdate = () => {          // video → tabella (sync bidirezionale)
        if (!useVideo) return;
        if (syncingFromVideo) { renderFrameInfo(); return; }
        const idx = timeToFrame(videoEl.currentTime);
        if (idx !== curIndex) { syncingFromVideo = true; setFrame(idx); syncingFromVideo = false; }
        else renderFrameInfo();               // aggiorna il "fotogramma letto" anche senza salti
      };
      videoEl.onseeked = () => renderFrameInfo();
      videoEl.src = `/api/review/video/${encodeURIComponent(sessionId)}/${encodeURIComponent(curCam)}`;
      videoEl.load();
    }).catch(() => {});
}

function setPlayRate(r) { if (videoEl) videoEl.playbackRate = r; }

// ── Ingrandimento del player: teatro e schermo intero (stile YouTube) ────────
// Il bersaglio del fullscreen è #review-stage, non il solo <video>: così restano a schermo
// anche i controlli, lo slider, FRAME CORRENTE, EVENTO e i tasti verdetto.
function reviewStage() { return document.getElementById('review-stage'); }
function isFullscreen() { return !!(document.fullscreenElement || document.webkitFullscreenElement); }

function toggleTheater() {
  const on = document.body.classList.toggle('theater');
  try { localStorage.setItem('faceid_theater', on ? '1' : '0'); } catch (e) {}
  const b = document.getElementById('theater-btn');
  if (b) b.textContent = on ? '▭ Esci da teatro' : '▭ Teatro';
}

function toggleFullscreen() {
  const el = reviewStage();
  if (!el) return;
  if (isFullscreen()) {
    (document.exitFullscreen || document.webkitExitFullscreen || function () {}).call(document);
  } else {
    const req = el.requestFullscreen || el.webkitRequestFullscreen;
    if (req) {
      // requestFullscreen può rifiutare (gesto utente mancante, permessi): non deve rompere nulla
      try { Promise.resolve(req.call(el)).catch(() => {}); } catch (e) {}
    }
  }
}

function onFullscreenChange() {
  const b = document.getElementById('fs-btn');
  if (b) b.textContent = isFullscreen() ? '⛶ Esci da schermo intero' : '⛶ Schermo intero';
}
document.addEventListener('fullscreenchange', onFullscreenChange);
document.addEventListener('webkitfullscreenchange', onFullscreenChange);

// Stato teatro ripristinato fra una sessione e l'altra
(function restoreTheater() {
  try {
    if (localStorage.getItem('faceid_theater') === '1') {
      document.body.classList.add('theater');
      const b = document.getElementById('theater-btn');
      if (b) b.textContent = '▭ Esci da teatro';
    }
  } catch (e) {}
})();

// ── Frame player ─────────────────────────────────────────────────────────────
// frame_index GLOBALE ↔ posizione nel video servito. `videoFirstFrame` arriva da segments.json
// (oggi sempre 0: tutte le sessioni sono a segmento singolo, verificato sull'archivio).
let videoFirstFrame = 0;
// Cerco il CENTRO del fotogramma, non il bordo: t = idx/FPS cade esattamente sulla soglia e in
// virgola mobile può finire nel fotogramma precedente (off-by-one silenzioso).
function frameToTime(idx) { return (Math.max(0, idx - videoFirstFrame) + 0.5) / FPS; }
function timeToFrame(t) { return videoFirstFrame + Math.floor(t * FPS); }

// Indice del fotogramma REALMENTE mostrato dal <video>: se non coincide con quello richiesto lo
// si vede, invece di descrivere un frame e mostrarne un altro.
function displayedFrame() {
  if (!useVideo || !videoEl || !Number.isFinite(videoEl.currentTime)) return null;
  return timeToFrame(videoEl.currentTime);
}

function renderFrameInfo() {
  const el = document.getElementById('frame-info');
  if (!el) return;
  const shown = displayedFrame();
  let tail = '';
  if (shown !== null) {
    tail = shown === curIndex
      ? ` · letto ${shown} ✓`
      : ` · <span class="text-amber-400">⚠ letto ${shown}</span>`;
  }
  el.innerHTML = `frame ${curIndex} / ${maxIndex} · ${vtime(curIndex)}${tail}`;
  drawTrackOverlay();
}

// ── Numeri delle tracce sul video ───────────────────────────────────────────────
// Ogni traccia valida presente nel fotogramma mostrato porta il suo T#, così il numero della
// tabella si ritrova sulla faccia; la traccia selezionata ha in più un riquadro evidenziato.
// Disegnato solo a schermo, su un canvas sopra il video: non tocca il video né i dati.
function drawTrackOverlay() {
  const vid = useVideo && videoEl;
  const cv = document.getElementById(vid ? 'overlay-video' : 'overlay-frame');
  const other = document.getElementById(vid ? 'overlay-frame' : 'overlay-video');
  if (other) other.getContext('2d').clearRect(0, 0, other.width, other.height);
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const cw = cv.clientWidth, ch = cv.clientHeight;
  if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) {
    cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  if (!tracksInfo || !cw || !ch) return;
  const src = vid ? videoEl : document.getElementById('frame-img');
  const sw = vid ? videoEl.videoWidth : (src && src.naturalWidth), sh = vid ? videoEl.videoHeight : (src && src.naturalHeight);
  if (!sw || !sh) return;
  // object-fit: contain → scala unica e bande nere centrate
  const sc = Math.min(cw / sw, ch / sh), ox = (cw - sw * sc) / 2, oy = (ch - sh * sc) / 2;
  const shown = displayedFrame();
  const f = shown !== null ? shown : curIndex;
  const sel = selectedSeg && selectedSeg.trackId != null ? selectedSeg.trackId : null;
  ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'bottom';
  detectionsAtFrame(f).forEach(d => {
    if (d.track_id == null || ambiguousTracks[d.track_id] || !d.bbox) return;
    const [top, right, bottom, left] = d.bbox;          // (top, right, bottom, left)
    const x = ox + left * sc, y = oy + top * sc, w = (right - left) * sc, h = (bottom - top) * sc;
    const isSel = d.track_id === sel;
    if (isSel) {
      ctx.save(); ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 3; ctx.setLineDash([6, 4]);
      ctx.strokeRect(x - 5, y - 5, w + 10, h + 10); ctx.restore();
    }
    const name = d.truth_source === 'review' && d.truth ? ' = ' + truthName(d.truth) : '';
    const label = `T${d.track_id}${name}`;
    const tw = ctx.measureText(label).width + 8;
    const ty = Math.max(16, y - (isSel ? 8 : 3));
    ctx.fillStyle = isSel ? '#22d3ee' : 'rgba(17,24,39,0.85)';
    ctx.fillRect(x, ty - 16, tw, 16);
    ctx.fillStyle = isSel ? '#082f49' : '#e5e7eb';
    ctx.fillText(label, x + 4, ty - 2);
  });
}
window.addEventListener('resize', () => drawTrackOverlay());
// Nel ripiego a fotogrammi JPEG il riquadro va ridisegnato quando l'immagine nuova è arrivata.
(function () { const im = document.getElementById('frame-img'); if (im) im.addEventListener('load', () => drawTrackOverlay()); })();

// Ricerca per numero: "3", "T3", "t 3" → seleziona la traccia, la evidenzia sul video e la porta
// in vista nella tabella e nella timeline.
function findTrack(q) {
  const box = document.getElementById('track-search');
  const m = String(q || '').match(/\d+/);
  if (!m) { toast('Scrivi il numero della traccia, per esempio 3 o T3.', 'warn'); return; }
  const tid = Number(m[0]);
  if (!tracksInfo) { toast('Questa sessione non ha tracce ricostruite: premi "Ricostruisci tracce".', 'warn'); return; }
  const k = segments.findIndex(sg => sg.trackId === tid);
  if (k < 0) {
    const any = tracksInfo.tracks.find(t => t.track_id === tid);
    toast(any ? `T${tid} è sulla camera ${any.camera_id}: cambiala dal menu Camera.`
              : `T${tid} non esiste: le tracce di questa sessione vanno da T1 a T${tracksInfo.n_tracks}.`, 'warn');
    return;
  }
  selectSegment(k);
  if (box) { box.value = ''; box.blur(); }   // libera i tasti 1-9 / 0 per l'etichettatura
  if (ambiguousTracks[tid]) toast(`T${tid} è ambigua (${ambiguousTracks[tid]}): visibile, ma non etichettabile.`, 'warn');
  else toast(`T${tid} selezionata: riquadro azzurro sul video. Premi 1-${gallery.length} o 0 per assegnarla.`, 'ok');
  const row = document.getElementById(`trow-T${tid}`);
  if (row) row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  const tr = document.querySelector(`#rows tr[data-track="${tid}"]`);
  if (tr) tr.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

// ── Blocco FRAME CORRENTE ────────────────────────────────────────────────────
// Le detection del SOLO frame visualizzato. Distingue tre esiti che oggi si confondono:
// volto accettato, volto respinto dalla soglia, e nessun volto rilevato dal detector.
function detectionsAtFrame(idx) {
  return detections.filter(d => String(d.camera_id) === String(curCam) && d.frame_index === idx);
}

function renderFrameBlock() {
  const box = document.getElementById('frame-detail');
  if (!box) return;
  const rows = detectionsAtFrame(curIndex);
  if (!rows.length) {
    box.innerHTML = '<div class="text-xs text-gray-400">⚪ <b>nessun volto rilevato in questo frame</b> '
      + '<span class="text-gray-600">(il detector non ha trovato volti — diverso da un volto respinto)</span></div>';
    return;
  }
  box.innerHTML = rows.map(d => {
    const dist = d.raw_cosine_distance;
    const accepted = d.predicted_person_id != null;
    const badge = accepted
      ? '<span class="text-emerald-400 font-semibold">✅ ACCETTATO</span>'
      : '<span class="text-amber-400 font-semibold">⛔ RESPINTO</span>';
    return `<div class="text-xs text-gray-300 flex flex-wrap items-center gap-x-3 gap-y-0.5">
      ${d.track_id != null
        ? `<span class="${selectedSeg && selectedSeg.trackId === d.track_id ? 'text-emerald-300 font-semibold' : 'text-gray-500'}">T${d.track_id}${selectedSeg && selectedSeg.trackId === d.track_id ? ' ◀ selezionata' : ''}</span>`
        : `<span class="text-gray-500">volto #${d.face_id}</span>`}
      <span>predetto <b>${esc(d.predicted_identity || '—')}</b></span>
      <span class="tabular-nums">dist ${dist == null ? '—' : dist.toFixed(3)}</span>
      ${badge}
      <span class="text-gray-600">soglia ${threshold == null ? '—' : threshold}</span>
    </div>`;
  }).join('');
}

// Perché il verdetto d'evento è quello: conteggio dei frame per esito (stessa logica di
// derivedVerdict, nessun ricalcolo delle metriche).
function segBreakdown(seg) {
  const t = segTruth(seg);
  const preds = seg.idxs.map(i => detections[i].predicted_person_id);
  if (!t) return null;
  if (t.non_mate) {
    const acc = preds.filter(p => p != null).length;
    return `${acc} accettati / ${preds.length - acc} respinti su ${preds.length} frame`;
  }
  let correct = 0, swap = 0, miss = 0;
  preds.forEach(p => { if (p == null) miss++; else if (p === t.true_person_id) correct++; else swap++; });
  return `${correct} corretti / ${swap} swap / ${miss} mancati su ${preds.length} frame`;
}

function setFrame(i) {
  if (!sessionId || curCam == null) return;
  curIndex = Math.max(0, Math.min(maxIndex, i));
  if (!noVideo && !useVideo) {
    document.getElementById('frame-img').src =
      `/api/validation/${encodeURIComponent(sessionId)}/frame/${encodeURIComponent(curCam)}/${curIndex}`;
  } else if (useVideo && videoEl && !syncingFromVideo) {
    const t = frameToTime(curIndex);          // tabella/slider → video
    if (Math.abs(videoEl.currentTime - t) > 0.5 / FPS) videoEl.currentTime = t;
  }
  document.getElementById('frame-slider').value = curIndex;
  renderFrameInfo();
  renderFrameBlock();
  renderEventBar();
  const seg = currentSegment();
  document.querySelectorAll('#rows tr').forEach(tr =>
    tr.classList.toggle('cur', seg && Number(tr.dataset.first) === seg.first && Number(tr.dataset.face) === seg.faceId));
}
function playPause() {
  if (useVideo && videoEl) {
    if (videoEl.paused) { videoEl.play(); document.getElementById('play-btn').textContent = '⏸ Pausa'; }
    else { videoEl.pause(); document.getElementById('play-btn').textContent = '▶ Play'; }
    return;
  }
  playTimer ? stopPlay() : startPlay();
}
function startPlay() {
  if (playTimer) return;
  document.getElementById('play-btn').textContent = '⏸ Pausa';
  playTimer = setInterval(() => { if (curIndex >= maxIndex) { stopPlay(); return; } setFrame(curIndex + 1); }, 1000 / FPS);
}
function stopPlay() {
  if (playTimer) { clearInterval(playTimer); playTimer = null; }
  if (useVideo && videoEl && !videoEl.paused) videoEl.pause();
  document.getElementById('play-btn').textContent = '▶ Play';
}

// ── Verdetto di sessione (C / X / E) ─────────────────────────────────────────
// Confermiamo CHI c'era davvero nel video; gli errori del modello sono il dato da misurare.
function verdictMsg(txt, cls) {
  const el = document.getElementById('verdict-msg');
  if (el) { el.className = 'text-xs ' + (cls || 'text-gray-500'); el.textContent = txt; }
}
function verdictOk() {
  if (!sessionId || typeof setSessionVerdict !== 'function') return;
  setSessionVerdict(sessionId, 'gt_ok', '').then(() => verdictMsg('✓ verità a terra confermata', 'text-emerald-400'));
}
function verdictMismatch() {
  if (!sessionId || typeof setSessionVerdict !== 'function') return;
  const who = prompt('Chi c\'era DAVVERO nel video? (nome, o vuoto per "sconosciuto")', '');
  if (who === null) return;
  setSessionVerdict(sessionId, 'mismatch', who || 'sconosciuto')
    .then(() => verdictMsg('✗ mismatch annotato: ' + (who || 'sconosciuto'), 'text-amber-400'));
}
function verdictExclude() {
  if (!sessionId || typeof excludeCurrentSession !== 'function') return;
  const reason = prompt('Motivo dell\'esclusione:', 'ripetizione errata');
  if (reason === null) return;
  excludeCurrentSession(sessionId, reason);
  verdictMsg('🚫 sessione esclusa: ' + reason, 'text-amber-400');
}
// Navigazione per POSIZIONE nella lista degli eventi, non per frame d'inizio: le tracce
// simultanee iniziano tutte allo stesso frame e prima venivano saltate.
function gotoEvent(dir) {
  stopPlay(); if (!segments.length) return;
  const cur = currentSegment();
  const k = cur ? segments.indexOf(cur) : -1;
  const next = segments[Math.max(0, Math.min(segments.length - 1, k + dir))];
  if (next && next !== cur) selectSegment(segments.indexOf(next));
}
function selectSegment(k) {
  const seg = segments[k]; if (!seg) return;
  stopPlay();
  selectedSeg = seg;
  // Al centro della traccia: il volto è a regime e il fotogramma è rappresentativo.
  const mid = seg.first + Math.floor((seg.last - seg.first) / 2);
  setFrame(curIndex >= seg.first && curIndex <= seg.last ? curIndex : mid);
  renderTimeline(); renderTrackTable();
}

// ── current-event true-identity control (manual correction / common session) ───
function renderEventBar() {
  const bar = document.getElementById('event-label-bar');
  const seg = currentSegment();
  if (!seg) { bar.innerHTML = '<p class="text-xs text-gray-600">Nessun evento per questa camera.</p>'; return; }
  const v = derivedVerdict(seg), vm = v ? VERDICT_META[v] : null, t = segTruth(seg);
  const subjBtns = gallery.map((g, k) =>
    `<button class="truth-btn ${t && t.true_person_id === g.id ? 'ring-2 ring-emerald-400' : ''}"
       onclick="assignTruth('${g.id}')">${k < 9 ? `<span class="text-gray-500 mr-1">${k + 1}</span>` : ''}${esc(g.name)}</button>`).join('');
  const breakdown = segBreakdown(seg);
  bar.innerHTML = `
    <div class="text-[11px] text-sky-300 font-semibold">EVENTO — aggregato dell'intera traccia
      <span class="text-gray-500 font-normal">(è questo il valore che entra nelle metriche, non il singolo frame)</span></div>
    <div class="text-[11px] text-gray-500">${seg.trackId != null ? `<b class="text-emerald-300">T${seg.trackId}</b>` : `volto ${seg.faceId}`} · frame ${seg.first}–${seg.last} (${vtime(seg.first)}–${vtime(seg.last)}) · ${seg.nFrames} frame con volto${seg.preset ? ' · cond. ' + esc(seg.preset) : ''}</div>
    <div class="text-xs text-gray-300">predetto <b>${esc(seg.pred)}</b> <span class="text-gray-600">(maggioranza)</span> · dist media ${seg.meanDist == null ? '—' : seg.meanDist.toFixed(3)}
      ${vm ? `· <span style="color:${vm.color}">● ${vm.label}</span>` : '· <span class="text-gray-500">senza verità</span>'}</div>
    ${breakdown ? `<div class="text-[11px] text-gray-400">breakdown: <b>${esc(breakdown)}</b> <span class="text-gray-600">← perché il verdetto è questo</span></div>` : ''}
    <div class="text-[11px] text-gray-500 pt-1">Correggi l'identità vera dell'evento:</div>
    <div class="flex flex-wrap gap-1.5">
      ${subjBtns || '<span class="text-[11px] text-amber-500">galleria non disponibile</span>'}
      <button class="truth-btn ${t && t.non_mate ? 'ring-2 ring-sky-400' : ''}" onclick="assignTruth(null)"><span class="text-gray-500 mr-1">0</span>Non-mate</button>
    </div>`;
}
// ── Tabella "Tracce da etichettare" ─────────────────────────────────────────────
// Solo le tracce sane della camera corrente, da sinistra a destra, una riga per persona, con la
// miniatura del volto. L'identità si assegna alla TRACCIA intera.
function soundTrackTruths() {
  if (!tracksInfo) return [];
  return tracksInfo.tracks
    .filter(t => !t.ambiguous && String(t.camera_id) === String(curCam))
    .sort((a, b) => a.x_min - b.x_min)
    .map(t => {
      const idxs = trackIdxs(t.track_id);
      const votes = {};
      idxs.forEach(i => {
        if (detections[i].truth_source !== 'review' || !detections[i].truth) return;
        const k = JSON.stringify(detections[i].truth); votes[k] = (votes[k] || 0) + 1;
      });
      const top = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
      const truth = top && top[1] * 2 > idxs.length ? JSON.parse(top[0]) : null;
      const ordered = idxs.slice().sort((a, b) => detections[a].frame_index - detections[b].frame_index);
      const pred = Object.entries(t.predicted || {}).sort((a, b) => b[1] - a[1])[0];
      return { t, idxs, truth, mid: ordered[Math.floor(ordered.length / 2)], pred };
    });
}

const thumbCache = {};   // sessione|camera|frame → Promise<Image>; nulla viene salvato su disco
function frameImage(frame) {
  const k = `${sessionId}|${curCam}|${frame}`;
  if (!thumbCache[k]) thumbCache[k] = new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im); im.onerror = rej;
    im.src = `/api/validation/${encodeURIComponent(sessionId)}/frame/${encodeURIComponent(curCam)}/${frame}`;
  });
  return thumbCache[k];
}
function drawThumb(canvas, det) {
  if (!canvas || !det || !det.bbox) return;
  frameImage(det.frame_index).then(im => {
    const [top, right, bottom, left] = det.bbox;   // convenzione accertata: (top, right, bottom, left)
    const w = right - left, h = bottom - top;
    // Testa e spalle: i vestiti sono spesso l'indizio più netto per distinguere due gemelli.
    const x0 = Math.max(0, left - 0.6 * w), x1 = Math.min(im.naturalWidth, right + 0.6 * w);
    const y0 = Math.max(0, top - 0.4 * h), y1 = Math.min(im.naturalHeight, bottom + 1.3 * h);
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    const sw = x1 - x0, sh = y1 - y0, sc = Math.min(canvas.width / sw, canvas.height / sh);
    ctx.drawImage(im, x0, y0, sw, sh, (canvas.width - sw * sc) / 2, (canvas.height - sh * sc) / 2, sw * sc, sh * sc);
  }).catch(() => {});
}

function renderTrackTable() {
  const el = document.getElementById('track-table');
  if (!el) return;
  const rows = soundTrackTruths();
  if (!rows.length) { el.classList.add('hidden'); el.innerHTML = ''; return; }
  const done = rows.filter(x => x.truth).length;
  const inScene = sessionInv ? sessionInv.in_scene : rows.length;
  const sceneOk = !declaredN || inScene === declaredN;
  const sel = selectedSeg ? selectedSeg.trackId : null;
  el.classList.remove('hidden');
  el.innerHTML = `
    <div class="flex flex-wrap items-baseline gap-x-3 text-xs px-1">
      <span class="font-semibold text-gray-200">Tracce da etichettare</span>
      <span class="${done === rows.length ? 'text-emerald-300' : 'text-amber-300'} font-semibold">${done}/${rows.length} etichettate</span>
      <span class="${sceneOk ? 'text-gray-400' : 'text-amber-300'}">${inScene} persone in scena · ${declaredN} soggetti dichiarati ${sceneOk ? '✓' : '⚠ non corrispondono'}</span>
    </div>
    <div class="text-[10px] text-gray-500 px-1">Miniature dal video registrato: riquadri e nomi del sistema sono impressi.
      Giudica da volto e vestiti; clicca una riga per vederla nel video. I frammenti ambigui non compaiono.</div>
    ${rows.map(({ t, truth, pred }) => {
      const k = segments.findIndex(sg => sg.trackId === t.track_id);
      const btns = gallery.map((g, j) =>
        `<button class="truth-btn ${truth && Number(truth.true_person_id) === Number(g.id) ? 'ring-2 ring-emerald-400' : ''}"
           onclick="event.stopPropagation(); assignTrack(${t.track_id}, ${Number(g.id)})">${j < 9 ? `<span class="text-gray-500 mr-1">${j + 1}</span>` : ''}${esc(g.name)}</button>`).join('');
      return `<div id="trow-T${t.track_id}" onclick="selectSegment(${k})" class="flex items-center gap-2 rounded-xl p-1.5 cursor-pointer
                  ${sel === t.track_id ? 'bg-emerald-950/40 ring-1 ring-emerald-700' : 'hover:bg-gray-800/60'}">
        <canvas id="thumb-T${t.track_id}" width="64" height="84" class="rounded-lg bg-black shrink-0"></canvas>
        <div class="min-w-0 flex-1 space-y-0.5">
          <div class="text-xs"><b class="text-emerald-300">T${t.track_id}</b>
            <span class="text-gray-500">x ${t.x_min}–${t.x_max} · frame ${t.first_frame}–${t.last_frame} (${t.n})</span></div>
          <div class="text-[11px] text-gray-400">il modello dice <b>${esc(pred ? pred[0] : '—')}</b>
            ${pred ? `(${pred[1]}/${t.n})` : ''} · dist mediana ${t.median_distance == null ? '—' : t.median_distance.toFixed(3)}</div>
          <div class="text-[11px]">verità a terra: ${truth ? `<b class="text-emerald-300">${esc(truthName(truth))}</b>` : '<b class="text-amber-300">da etichettare</b>'}</div>
          <div class="flex flex-wrap gap-1 pt-0.5">${btns}
            <button class="truth-btn ${truth && truth.non_mate ? 'ring-2 ring-sky-400' : ''}"
              onclick="event.stopPropagation(); assignTrack(${t.track_id}, null)"><span class="text-gray-500 mr-1">0</span>Non-mate</button></div>
        </div>
      </div>`;
    }).join('')}`;
  rows.forEach(({ t, mid }) => drawThumb(document.getElementById(`thumb-T${t.track_id}`), detections[mid]));
}

// ── Salvataggio della verità a terra ───────────────────────────────────────────
function toast(msg, kind) {
  const el = document.getElementById('review-toast');
  if (!el) { if (kind !== 'ok') alert(msg); return; }
  const cls = { ok: 'bg-emerald-950/80 border border-emerald-700 text-emerald-200',
                warn: 'bg-amber-950/80 border border-amber-700 text-amber-200',
                err: 'bg-rose-950/80 border border-rose-700 text-rose-200' }[kind || 'ok'];
  el.className = 'rounded-xl px-3 py-2 text-xs font-medium ' + cls;
  el.textContent = msg;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add('hidden'), kind === 'ok' ? 4000 : 8000);
}
function truthName(t) {
  if (!t) return '—';
  if (t.non_mate) return 'Non-mate';
  return (gallery.find(g => Number(g.id) === Number(t.true_person_id)) || {}).name || ('#' + t.true_person_id);
}
// Tutte le detection della traccia sulla camera corrente (una traccia può essere spezzata in più
// eventi da un buco: l'identità vera è della persona, quindi vale per tutta la traccia).
function trackIdxs(tid) {
  const out = [];
  detections.forEach((d, i) => { if (d.track_id === tid && String(d.camera_id) === String(curCam)) out.push(i); });
  return out;
}
// Unicità della verità a terra: una persona iscritta non può essere due volti dello stesso frame.
// Conta solo ciò che è stato etichettato in revisione (la GT dichiarata a monte nelle sessioni
// "crossing" è stampata su tutti i volti: è il problema della regola di esclusione, non un errore).
function uniquenessClash(idxs, pid) {
  if (pid == null) return [];
  const mine = new Set(idxs);
  const frames = new Set(idxs.map(i => detections[i].frame_index));
  const byTrack = {};
  detections.forEach((d, i) => {
    if (mine.has(i) || String(d.camera_id) !== String(curCam) || !frames.has(d.frame_index)) return;
    if (d.truth_source === 'review' && d.truth && Number(d.truth.true_person_id) === Number(pid)) {
      const k = d.track_id != null ? 'T' + d.track_id : 'volto #' + d.face_id;
      byTrack[k] = (byTrack[k] || 0) + 1;
    }
  });
  return Object.entries(byTrack);
}
function assignTruth(personId) {
  const seg = currentSegment();
  if (!seg || !sessionId) { toast('Nessun evento selezionato: clicca una riga della tabella tracce o della timeline.', 'warn'); return; }
  // Traccia ambigua: l'associazione non è affidabile, assegnarle un'identità fabbricherebbe
  // verità a terra. Si rifiuta invece di inventare.
  if (seg.ambiguous) {
    toast(`T${seg.trackId}: traccia non etichettabile (${seg.ambiguousReason}). Resta esclusa dal calcolo.`, 'warn');
    return;
  }
  if (maxFacesPerFrame() > 1 && !tracksInfo) {
    toast('Sessione multi-volto senza tracce ricostruite: face_id non identifica una persona. '
        + 'Premi "Ricostruisci tracce" prima di etichettare.', 'warn');
    return;
  }
  const idxs = seg.trackId != null ? trackIdxs(seg.trackId) : seg.idxs;
  saveTruth(idxs, personId, seg.trackId, seg.trackId != null ? nextTodoTrack : () => gotoEvent(1));
}
function assignTrack(tid, personId) {
  if (ambiguousTracks[tid]) { toast(`T${tid}: traccia non etichettabile (${ambiguousTracks[tid]}).`, 'warn'); return; }
  saveTruth(trackIdxs(tid), personId, tid, nextTodoTrack);
}
// Dopo un'etichetta si passa alla prossima traccia valida ancora senza verità a terra.
function nextTodoTrack() {
  const todo = soundTrackTruths().find(x => !x.truth);
  if (!todo) { toast(`✓ Tutte le ${soundTrackTruths().length} tracce valide di questa sessione sono etichettate.`, 'ok'); return; }
  const k = segments.findIndex(sg => sg.trackId === todo.t.track_id);
  if (k >= 0) selectSegment(k);
}
function saveTruth(idxs, personId, tid, after) {
  if (!idxs.length || !sessionId) return;
  const truth = personId == null ? { non_mate: true } : { true_person_id: Number(personId) };
  const who = tid != null ? `T${tid}` : 'evento';
  const clash = uniquenessClash(idxs, truth.true_person_id);
  if (clash.length) {
    toast(`Rifiutato: ${truthName(truth)} è già la verità a terra di ${clash.map(([k, n]) => `${k} (${n} frame in comune)`).join(', ')}. `
        + `Una persona non può essere due volti dello stesso fotogramma: correggi prima l'altra traccia.`, 'err');
    return;
  }
  const labels = idxs.map(i => { const d = detections[i]; return { camera_id: d.camera_id, frame_index: d.frame_index, face_id: d.face_id, track_id: d.track_id ?? null, ...truth }; });
  // Verità a terra dichiarata a monte (contesto della corsa o mappa posizionale), per detection:
  // se la nuova etichetta la contraddice è una CORREZIONE a posteriori e serve un motivo, che
  // finisce nello stato di revisione e nell'export.
  const declaredOf = d => d.non_mate === true ? { non_mate: true }
                        : d.true_person_id != null ? { true_person_id: Number(d.true_person_id) } : null;
  const same = (a, b) => !!a && !!b && (a.non_mate || b.non_mate ? !!a.non_mate && !!b.non_mate
                                                                 : a.true_person_id === b.true_person_id);
  const contradicts = idxs.some(i => { const dt = declaredOf(detections[i]); return dt && !same(dt, truth); });
  let reason = null;
  if (contradicts) {
    const kind = sessionInv && sessionInv.gt_mode && sessionInv.gt_mode.startsWith('run')
      ? 'GT del soggetto dichiarato applicata a tutti i volti del fotogramma'
      : 'soggetti dichiarati a monte non corrispondenti alla scena';
    reason = prompt('Questa etichetta CORREGGE la verità a terra dichiarata a monte.\n'
                  + 'Verrà registrata come correzione a posteriori, con il valore originale.\n\nMotivo:', kind);
    if (reason == null || !reason.trim()) { toast('Correzione annullata: nessun motivo, nulla salvato.', 'warn'); return; }
  }
  // Dentro una campagna le etichette vanno nello store di revisione (accanto a review_state.json):
  // la copia dell'esperimento non va scritta. Fuori da una campagna resta il labels.jsonl storico
  // (rifiutato dal server in modalità archivio).
  const url = useReviewStore ? `/api/validation/${encodeURIComponent(sessionId)}/review-labels`
                             : `/api/validation/${encodeURIComponent(sessionId)}/labels`;
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' },
               body: JSON.stringify({ labels, reason }) })
    .then(r => r.json().then(j => ({ ok: r.ok, j })))
    .then(({ ok, j }) => {
      if (!ok) {
        const c = (j.conflicts || []).map(x => `T${(x.track_ids || []).join('/T')} su ${x.n_frames} frame`).join(', ');
        toast(`NON salvato: ${j.error || 'errore del server'}${c ? ' (' + c + ')' : ''}`, 'err');
        return;
      }
      // Il pannello mostra l'etichetta solo dopo che il server l'ha salvata davvero.
      idxs.forEach(i => { detections[i].truth = truth; detections[i].truth_source = 'review'; });
      toast(`✓ ${who} → ${truthName(truth)} · ${j.saved} detection salvate`
          + (j.corrections ? ` (${j.corrections} correzioni a posteriori)` : ''), 'ok');
      renderEventBar(); renderTimeline(); renderTrackTable(); renderTrackBadge(); drawTrackOverlay();
      if (after) after();
    })
    .catch(() => toast('NON salvato: il server non risponde.', 'err'));
}

// ── Timeline ───────────────────────────────────────────────────────────────────
function renderTimeline() {
  const fst = document.getElementById('filter-status').value;
  const tbody = document.getElementById('rows');
  // Tracce sane ancora senza verità a terra di revisione: sono quelle da cercare e sistemare.
  const todoTracks = new Set(soundTrackTruths().filter(x => !x.truth).map(x => x.t.track_id));
  const selT = selectedSeg && selectedSeg.trackId != null ? selectedSeg.trackId : null;
  const shown = segments.filter(s => {
    const labelled = !!segTruth(s);
    if (fst === 'all') return true;
    if (fst === 'todo') return s.trackId != null && todoTracks.has(s.trackId);
    if (fst === 'selected') return s === selectedSeg || (selT != null && s.trackId === selT);
    return fst === 'labelled' ? labelled : !labelled;
  });
  if (!segments.length) tbody.innerHTML = '<tr><td colspan="6" class="py-3 px-2 text-gray-600">Nessun evento.</td></tr>';
  else if (!shown.length) tbody.innerHTML = '<tr><td colspan="6" class="py-3 px-2 text-gray-600">Nessun evento per il filtro.</td></tr>';
  else tbody.innerHTML = shown.map(s => {
    const t = segTruth(s), v = derivedVerdict(s), vm = v ? VERDICT_META[v] : null, cur = currentSegment();
    const truthLabel = !t ? '<span class="text-gray-600">—</span>'
      : t.non_mate ? '<span class="text-sky-400">Non-mate</span>'
      : esc((gallery.find(g => g.id === t.true_person_id) || {}).name || ('#' + t.true_person_id));
    const who = s.trackId != null
      ? `<span class="text-[10px] ${s.ambiguous ? 'text-amber-500' : 'text-emerald-500'}" title="${esc(s.ambiguousReason || 'traccia ricostruita')}">T${s.trackId}${s.ambiguous ? ' ⚠' : ''}</span>`
        + (todoTracks.has(s.trackId) ? ' <b class="text-[10px] text-amber-300">da etichettare</b>' : '')
      : `<span class="text-[10px] text-gray-600">volto #${s.faceId}</span>`;
    return `<tr data-first="${s.first}" data-face="${s.faceId}" data-track="${s.trackId ?? ''}" onclick="selectSegment(${segments.indexOf(s)})"
        class="border-t border-gray-800/50 cursor-pointer ${s.ambiguous ? 'opacity-60' : ''} ${cur === s ? 'cur' : ''} ${selT != null && s.trackId === selT && cur !== s ? 'bg-emerald-950/30' : ''}">
      <td class="py-1.5 px-2">${vtime(s.first)}<span class="text-gray-600">–${vtime(s.last)}</span><br><span class="text-[10px] text-gray-600">f ${s.first}–${s.last}</span> ${who}</td>
      <td class="py-1.5 px-2">${esc(s.pred)}</td>
      <td class="py-1.5 px-2 text-right">${s.nFrames}</td>
      <td class="py-1.5 px-2 text-[11px] text-gray-400">${esc(s.preset || '—')}</td>
      <td class="py-1.5 px-2">${truthLabel}</td>
      <td class="py-1.5 px-2">${vm ? `<span class="font-medium" style="color:${vm.color}">● ${vm.label}</span>` : '<span class="text-gray-600">—</span>'}</td>
    </tr>`;
  }).join('');
  const labelled = segments.filter(s => segTruth(s)).length;
  document.getElementById('progress').textContent = `${labelled}/${segments.length} eventi con verità`;
}

// Un menu a tendina che resta col focus si "mangiava" i tasti 0-9 senza dirlo (e cambiava
// l'opzione scelta): ora rilascia il focus dopo ogni scelta, e un numero premuto su un menu va
// comunque all'etichettatura.
document.addEventListener('change', e => {
  if (e.target.tagName === 'SELECT' && e.target.closest('#gt-review-section')) e.target.blur();
});
document.addEventListener('keydown', e => {
  if (/input|textarea/i.test(e.target.tagName)) return;
  if (/select/i.test(e.target.tagName)) {
    if (!/^[0-9]$/.test(e.key) || !e.target.closest('#gt-review-section')) return;
    e.preventDefault(); e.target.blur();
  }
  if (e.key === 'ArrowRight') { e.preventDefault(); stopPlay(); setFrame(curIndex + 1); return; }
  if (e.key === 'ArrowLeft')  { e.preventDefault(); stopPlay(); setFrame(curIndex - 1); return; }
  if (e.key === ' ') { e.preventDefault(); playPause(); return; }
  if (e.key === 'f' || e.key === 'F') { e.preventDefault(); toggleFullscreen(); return; }
  if (e.key === 't' || e.key === 'T') { e.preventDefault(); toggleTheater(); return; }
  // Verdetto rapido di sessione + navigazione fra sessioni (revisione offline)
  if (e.key === 'c' || e.key === 'C') { e.preventDefault(); verdictOk(); return; }
  if (e.key === 'x' || e.key === 'X') { e.preventDefault(); verdictMismatch(); return; }
  if (e.key === 'e' || e.key === 'E') { e.preventDefault(); verdictExclude(); return; }
  if (e.key === 'ArrowDown' || e.key === ']') {
    if (typeof stepReviewSession === 'function') { e.preventDefault(); stepReviewSession(1); } return;
  }
  if (e.key === 'ArrowUp' || e.key === '[') {
    if (typeof stepReviewSession === 'function') { e.preventDefault(); stepReviewSession(-1); } return;
  }
  if (e.key === '0') { e.preventDefault(); assignTruth(null); return; }
  if (/^[1-9]$/.test(e.key)) {
    e.preventDefault();
    const g = gallery[Number(e.key) - 1];
    if (g) assignTruth(g.id);
    else toast(`Nessun iscritto sul tasto ${e.key}: la galleria ne ha ${gallery.length}.`, 'warn');
  }
});

// ── Metrics ─────────────────────────────────────────────────────────────────
function computeMetrics() {
  if (!sessionId) return;
  fetch(`/api/validation/${encodeURIComponent(sessionId)}/metrics`, { method: 'POST' }).then(r => r.json()).then(renderMetrics).catch(() => alert('Errore calcolo metriche.'));
}
const pct = x => x == null ? '—' : (x * 100).toFixed(1) + '%';
const ciStr = b => (b.ci95 && b.ci95[0] != null) ? `IC95 ${pct(b.ci95[0])}–${pct(b.ci95[1])}` : '';
function rateCard(title, b, color) {
  const warn = b.low_error_warning ? ' <span title="meno di 30 errori: stima imprecisa">⚠</span>' : '';
  const r3 = b.rule_of_3_upper != null ? `<br><span class="text-[10px] text-gray-500">0 errori → ≤ ${pct(b.rule_of_3_upper)} (regola del 3)</span>` : '';
  return `<div class="bg-gray-950 rounded-xl px-3 py-2"><div class="text-[10px] text-gray-500 uppercase tracking-wide">${title}${warn}</div>
    <div class="font-semibold" style="color:${color}">${pct(b.value)}</div>
    <div class="text-[10px] text-gray-500">${b.errors}/${b.n} · ${ciStr(b)}${r3}</div></div>`;
}
function renderMetrics(m) {
  document.getElementById('metrics-out').classList.remove('hidden');
  const c = m.counts, faf = m.fnir_at_fpir || {};
  const plain = [
    ['Eventi mate', c.mate_events], ['Eventi non-mate', c.non_mate_events],
    ['EER', m.eer && m.eer.value != null ? `${pct(m.eer.value)} @ ${m.eer.threshold}` : '—'],
    ['Rank-1', pct(m.rank1)],
    ['FNIR @ FPIR 1%', faf['0.01'] ? pct(faf['0.01'].fnir) : '—'],
    ['FNIR @ FPIR 0.3%', faf['0.003'] ? pct(faf['0.003'].fnir) : '—'],
  ];
  document.getElementById('metrics-cards').innerHTML =
    rateCard('FPIR (falsi positivi)', m.fpir, '#ef4444') + rateCard('FNIR (mate mancati)', m.fnir, '#f59e0b') +
    plain.map(([k, v]) => `<div class="bg-gray-950 rounded-xl px-3 py-2"><div class="text-[10px] text-gray-500 uppercase tracking-wide">${k}</div><div class="text-gray-100 font-semibold">${v}</div></div>`).join('');
  document.getElementById('caveats').innerHTML = (m.caveats || []).map(t =>
    `<div class="text-[11px] text-amber-400/90 bg-amber-500/10 border border-amber-500/20 rounded-lg px-3 py-1.5">⚠ ${esc(t)}</div>`).join('');
  document.getElementById('metrics-note').textContent =
    `${c.labelled_detections}/${c.total_detections} detection con verità · ${c.total_events} eventi · FAR/FRR ${pct(m.aliases.far)}/${pct(m.aliases.frr)} · esportato metrics.json + det_curve.csv + cmc.csv.`;

  const thrBox = document.getElementById('threshold-apply');
  if (m.eer && m.eer.threshold != null) {
    thrBox.style.display = ''; document.getElementById('eer-thr').textContent = m.eer.threshold;
    document.getElementById('thr-input').value = m.eer.threshold; document.getElementById('thr-msg').textContent = '';
  } else { thrBox.style.display = 'none'; }

  // per-condition breakdown
  const bd = document.getElementById('breakdown');
  const cond = m.per_condition || {};
  if (Object.keys(cond).length) {
    bd.classList.remove('hidden');
    document.getElementById('breakdown-rows').innerHTML = Object.entries(cond).map(([cid, cm]) =>
      `<tr class="border-t border-gray-800/50"><td class="py-1 px-2">${esc(cid)}</td>
        <td class="py-1 px-2 text-right">${cm.counts.mate_events}</td>
        <td class="py-1 px-2 text-right">${cm.counts.non_mate_events}</td>
        <td class="py-1 px-2 text-right">${pct(cm.fpir.value)}</td>
        <td class="py-1 px-2 text-right">${pct(cm.fnir.value)}</td>
        <td class="py-1 px-2 text-right">${pct(cm.rank1)}</td></tr>`).join('');
  } else { bd.classList.add('hidden'); }

  drawDet(m); drawCmc(m);
}
function drawDet(m) {
  const curve = (m.det_curve || []).filter(p => p.fpir != null && p.fnir != null);
  if (detChart) detChart.destroy();
  detChart = new Chart(document.getElementById('det-chart'), {
    type: 'line', data: { labels: curve.map(p => p.threshold.toFixed(2)),
      datasets: [{ label: 'FPIR', data: curve.map(p => p.fpir), borderColor: '#ef4444', pointRadius: 0, borderWidth: 2 },
                 { label: 'FNIR', data: curve.map(p => p.fnir), borderColor: '#f59e0b', pointRadius: 0, borderWidth: 2 }] },
    options: { animation: false,
      scales: { x: { title: { display: true, text: 'soglia', color: '#6b7280' }, ticks: { color: '#6b7280', maxTicksLimit: 8, font: { size: 9 } }, grid: { color: 'rgba(75,85,99,.2)' } },
                y: { min: 0, max: 1, ticks: { color: '#6b7280', font: { size: 9 } }, grid: { color: 'rgba(75,85,99,.2)' } } },
      plugins: { legend: { labels: { color: '#9ca3af', font: { size: 10 } } },
        title: { display: !!(m.eer && m.eer.value != null), color: '#e5e7eb', font: { size: 11 },
                 text: (m.eer && m.eer.value != null) ? `EER ≈ ${(m.eer.value*100).toFixed(1)}% @ ${m.eer.threshold}` : '' } } },
  });
}
function drawCmc(m) {
  const cmc = m.cmc || [];
  if (cmcChart) cmcChart.destroy();
  if (!cmc.length) { cmcChart = null; return; }
  cmcChart = new Chart(document.getElementById('cmc-chart'), {
    type: 'line', data: { labels: cmc.map(p => 'rank ' + p.rank),
      datasets: [{ label: 'CMC', data: cmc.map(p => p.rate), borderColor: '#10b981', backgroundColor: 'rgba(16,185,129,.15)', pointRadius: 3, borderWidth: 2, fill: true, stepped: true }] },
    options: { animation: false, scales: { y: { min: 0, max: 1, ticks: { color: '#6b7280', font: { size: 9 } }, grid: { color: 'rgba(75,85,99,.2)' } }, x: { ticks: { color: '#6b7280', font: { size: 9 } }, grid: { color: 'rgba(75,85,99,.2)' } } }, plugins: { legend: { display: false } } },
  });
}
function applyThreshold() {
  const value = parseFloat(document.getElementById('thr-input').value);
  if (isNaN(value)) { document.getElementById('thr-msg').textContent = 'valore non valido'; return; }
  fetch('/api/settings/match_threshold', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ value }) })
    .then(r => r.json()).then(d => { document.getElementById('thr-msg').textContent = d.error ? '⚠ ' + d.error : `✓ soglia ${d.value} applicata${d.persisted ? ' e salvata nel .env' : ''}.`; })
    .catch(() => { document.getElementById('thr-msg').textContent = '⚠ errore di rete'; });
}

refreshSessions();
