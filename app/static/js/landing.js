import { loadSession } from './session.js';

document.documentElement.classList.add('js');

// The switcher: without script every screen shows in order; with it, one at a time.
const tabs = [...document.querySelectorAll('#screen-tabs [role="tab"]')];
function select(tab) {
  tabs.forEach((t) => {
    const on = t === tab;
    t.setAttribute('aria-selected', String(on));
    t.tabIndex = on ? 0 : -1;
    document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
  });
}
tabs.forEach((t, i) => {
  t.addEventListener('click', () => select(t));
  t.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    select(next);
  });
});
if (tabs.length) select(tabs[0]);

// With Supabase login on, offer "Log in" next to the app; signed in, say whose notes they are.
loadSession().then((s) => {
  if (!s.auth) return;
  if (s.session) {
    ['nav-open', 'hero-open', 'close-open'].forEach((id) => { document.getElementById(id).textContent = 'Open your notes'; });
  } else {
    document.getElementById('nav-login').hidden = false;
    document.getElementById('hero-login').hidden = false;
  }
}).catch(() => {});
