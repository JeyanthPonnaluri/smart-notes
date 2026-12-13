import { api, loadSession } from './session.js';

const $ = (id) => document.getElementById(id);
const CATS = ['Study', 'Money', 'Travel', 'Shopping'];

const state = {
  notes: [],          // every note the user can see
  results: null,      // search results, or null when not searching
  cat: '',            // '', one of CATS, or 'Uncertain'
  q: '',
  newId: null,        // the note saved last, highlighted once
  message: null,      // the search's "no good matches" line
};

// ------------------------------------------------------------- helpers
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text; // never innerHTML: note text stays text
  if (cls) e.className = cls;
  return e;
}

function readUrl() {
  const p = new URLSearchParams(location.search);
  const cat = p.get('category') || '';
  state.cat = CATS.includes(cat) || cat === 'Uncertain' ? cat : '';
  state.q = (p.get('q') || '').trim();
}

function writeUrl() {
  const p = new URLSearchParams();
  if (state.cat) p.set('category', state.cat);
  if (state.q) p.set('q', state.q);
  const qs = p.toString();
  history.replaceState(null, '', location.pathname + (qs ? '?' + qs : ''));
}

function setStatus(text, kind) {
  const s = $('compose-status');
  s.textContent = text;
  s.className = 'compose__status' + (kind ? ' is-' + kind : '');
}

function busy(button, on) {
  button.disabled = on;
  button.toggleAttribute('aria-busy', on);
}

// ------------------------------------------------------------- rendering
function categoryCell(n) {
  const td = el('td');
  const chips = el('div', null, 'chips');
  chips.append(el('span', n.category, 'chip'));
  if (n.uncertain) {
    const d = el('span', 'Uncertain', 'chip chip--doubt');
    d.title = `The model is ${Math.round(n.confidence * 100)}% sure. This note may fit none of the four categories; ${n.category} is only its best guess.`;
    chips.append(d);
  }
  td.append(chips);
  return td;
}

function deleteButton(n) {
  const b = el('button', 'Delete', 'btn btn--quiet');
  b.type = 'button';
  b.setAttribute('aria-label', `Delete ${n.id}`);
  let armed = null;
  b.addEventListener('click', async () => {
    if (!armed) { // first click arms, second confirms
      b.textContent = 'Confirm delete';
      b.classList.add('btn--danger');
      armed = setTimeout(() => { armed = null; b.textContent = 'Delete'; b.classList.remove('btn--danger'); }, 4000);
      return;
    }
    clearTimeout(armed);
    busy(b, true);
    try {
      await api('/notes/' + encodeURIComponent(n.id), { method: 'DELETE' });
      state.notes = state.notes.filter((x) => x.id !== n.id);
      if (state.results) state.results = state.results.filter((x) => x.id !== n.id);
      setStatus(`Deleted ${n.id}.`, 'ok');
      render();
    } catch (err) {
      busy(b, false);
      setStatus(`${n.id} was not deleted: ${err.message}`, 'error');
    }
  });
  return b;
}

function row(n, scoreKey) {
  const tr = el('tr');
  if (n.id === state.newId) tr.className = 'is-new';
  const score = scoreKey === 'score' ? n.score : n.confidence;
  const scoreTd = el('td', score.toFixed(2), 'score');
  scoreTd.title = scoreKey === 'score' ? 'Search relevance (cosine similarity)' : 'Model confidence (top probability)';
  const actions = el('td', null, 'actions');
  actions.append(deleteButton(n));
  tr.append(el('td', n.id, 'id'), el('td', n.text, 'note-text'), categoryCell(n), scoreTd, actions);
  return tr;
}

function visibleNotes() {
  if (state.results) return state.results;
  if (state.cat === 'Uncertain') return state.notes.filter((n) => n.uncertain);
  if (state.cat) return state.notes.filter((n) => n.category === state.cat);
  return state.notes;
}

function renderCounts() {
  const count = (c) => (c === '' ? state.notes.length
    : c === 'Uncertain' ? state.notes.filter((n) => n.uncertain).length
    : state.notes.filter((n) => n.category === c).length);
  document.querySelectorAll('[data-count]').forEach((s) => { s.textContent = count(s.dataset.count); });
  document.querySelectorAll('#tabs [role="tab"]').forEach((t) => {
    const on = !state.results && t.dataset.cat === state.cat;
    t.setAttribute('aria-selected', String(on));
    t.tabIndex = on || (state.results && t.dataset.cat === '') ? 0 : -1;
  });
}

function render() {
  const list = visibleNotes();
  const searching = Boolean(state.results);
  $('ledger-title').textContent = searching ? `Results for “${state.q}”`
    : state.cat === 'Uncertain' ? 'Uncertain notes'
    : state.cat ? `${state.cat} notes` : 'All notes';
  $('ledger-meta').textContent = searching
    ? (list.length ? `${list.length} matching, best first` : '')
    : `${list.length} ${list.length === 1 ? 'note' : 'notes'}`;
  $('score-head').textContent = searching ? 'Relevance' : 'Confidence';
  $('clear-search').hidden = !searching;
  $('load-starter').hidden = searching || state.notes.some((n) => n.id === 'N001');

  const rows = $('rows');
  rows.replaceChildren(...list.map((n) => row(n, searching ? 'score' : 'confidence')));
  $('notes').hidden = list.length === 0;
  $('state-error').hidden = true;

  const empty = $('state-empty');
  empty.hidden = list.length > 0;
  if (!list.length) {
    if (searching) {
      $('empty-title').textContent = 'No good matches';
      $('empty-line').textContent = 'Nothing scored above the relevance cut-off. Try other words, or clear the search.';
      $('empty-action').textContent = 'Clear search';
      $('empty-action').dataset.act = 'clear';
    } else if (state.cat) {
      $('empty-title').textContent = state.cat === 'Uncertain' ? 'Nothing uncertain' : `No ${state.cat} notes`;
      $('empty-line').textContent = state.cat === 'Uncertain'
        ? 'Every note so far was filed with confidence. Notes the model cannot place show up here.'
        : `Notes the model files under ${state.cat} show up here.`;
      $('empty-action').textContent = 'Show all notes';
      $('empty-action').dataset.act = 'all';
    } else {
      $('empty-title').textContent = 'No notes yet';
      $('empty-line').textContent = 'Write one above, or load the 12 sample notes the assessment ships with.';
      $('empty-action').textContent = 'Load the 12 sample notes';
      $('empty-action').dataset.act = 'starter';
    }
  }
  renderCounts();
}

function showError(err) {
  $('rows').replaceChildren();
  $('notes').hidden = true;
  $('state-empty').hidden = true;
  $('state-error').hidden = false;
  $('error-line').textContent = err.message;
}

// ------------------------------------------------------------- data
async function loadNotes() {
  try {
    state.notes = await api('/notes');
    if (state.q) await runSearch(state.q); else render();
  } catch (err) {
    showError(err);
  }
}

async function runSearch(q) {
  state.q = q;
  const r = await api('/search?q=' + encodeURIComponent(q));
  state.results = r.results;
  writeUrl();
  render();
}

// ------------------------------------------------------------- events
$('compose').addEventListener('submit', async (e) => {
  e.preventDefault();
  const input = $('note-text');
  const text = input.value.trim();
  if (!text) {
    input.setAttribute('aria-invalid', 'true');
    setStatus('Write something first: an empty note has nothing to file.', 'error');
    input.focus();
    return;
  }
  input.removeAttribute('aria-invalid');
  const button = $('save');
  busy(button, true);
  setStatus('Filing…');
  try {
    const n = await api('/notes', { method: 'POST', body: JSON.stringify({ text }) });
    state.notes.push(n);
    state.newId = n.id;
    const pct = Math.round(n.confidence * 100);
    if (n.uncertain) setStatus(`Saved ${n.id}, marked uncertain: ${n.category} is a guess at ${pct}%, and it may fit no category.`, 'doubt');
    else setStatus(`Saved ${n.id} under ${n.category}, ${pct}% sure.`, 'ok');
    input.value = '';
    if (state.results) { state.results = null; state.q = ''; $('q').value = ''; }
    if (state.cat && state.cat !== n.category && !(state.cat === 'Uncertain' && n.uncertain)) state.cat = '';
    writeUrl();
    render();
  } catch (err) {
    setStatus(`Not saved: ${err.message}`, 'error');
  } finally {
    busy(button, false);
  }
});

$('search').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = $('q').value.trim();
  if (!q) { clearSearch(); return; }
  try { await runSearch(q); } catch (err) { setStatus(`Search failed: ${err.message}`, 'error'); }
});

function clearSearch() {
  state.results = null;
  state.q = '';
  $('q').value = '';
  writeUrl();
  render();
}
$('clear-search').addEventListener('click', clearSearch);

async function loadStarter(button) {
  busy(button, true);
  try {
    const r = await api('/notes/load-starter', { method: 'POST' });
    setStatus(r.added ? `Loaded ${r.added} sample notes, N001 to N012.` : 'The sample notes are already here.', 'ok');
    await loadNotes();
  } catch (err) {
    setStatus(`Sample notes not loaded: ${err.message}`, 'error');
  } finally {
    busy(button, false);
  }
}
$('load-starter').addEventListener('click', (e) => loadStarter(e.currentTarget));

$('empty-action').addEventListener('click', (e) => {
  const act = e.currentTarget.dataset.act;
  if (act === 'clear') clearSearch();
  else if (act === 'all') { state.cat = ''; writeUrl(); render(); }
  else loadStarter(e.currentTarget);
});

$('retry').addEventListener('click', () => { $('state-error').hidden = true; loadNotes(); });

const tabs = [...document.querySelectorAll('#tabs [role="tab"]')];
tabs.forEach((t, i) => {
  t.addEventListener('click', () => {
    state.cat = t.dataset.cat;
    state.results = null; state.q = ''; $('q').value = '';
    writeUrl();
    render();
  });
  t.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    next.click();
  });
});

// ------------------------------------------------------------- start
(async () => {
  readUrl();
  $('q').value = state.q;
  const s = await loadSession();
  if (s.auth && !s.session) {
    location.replace('/login?next=' + encodeURIComponent(location.pathname + location.search));
    return;
  }
  if (s.auth) {
    $('user').hidden = false;
    $('user-email').textContent = s.session.user.email;
    $('sign-out').addEventListener('click', async () => { await s.supa.auth.signOut(); location.assign('/login'); });
  }
  await loadNotes();
})();
