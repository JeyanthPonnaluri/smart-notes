import { loadSession } from './session.js';

const $ = (id) => document.getElementById(id);
let mode = 'login'; // or 'signup'

// Only same-site paths are allowed as a redirect target after logging in.
function nextUrl() {
  const n = new URLSearchParams(location.search).get('next') || '/app';
  return n.startsWith('/') && !n.startsWith('//') ? n : '/app';
}

function setMode(m) {
  mode = m;
  const login = m === 'login';
  $('tab-login').setAttribute('aria-selected', String(login));
  $('tab-signup').setAttribute('aria-selected', String(!login));
  $('tab-login').tabIndex = login ? 0 : -1;
  $('tab-signup').tabIndex = login ? -1 : 0;
  $('auth-form').setAttribute('aria-labelledby', login ? 'tab-login' : 'tab-signup');
  $('submit').textContent = login ? 'Log in' : 'Create account';
  $('password').autocomplete = login ? 'current-password' : 'new-password';
  setStatus('');
}

function setStatus(text, kind) {
  $('status').textContent = text;
  $('status').className = 'auth__status' + (kind ? ' is-' + kind : '');
}

function fieldError(input, help, message, fallback) {
  input.toggleAttribute('aria-invalid', Boolean(message));
  if (message) input.setAttribute('aria-invalid', 'true');
  help.textContent = message || fallback;
  help.classList.toggle('is-error', Boolean(message));
}

function validate() {
  const email = $('email'), pw = $('password');
  const emailBad = !email.value.trim() ? 'Enter your email.' : !email.checkValidity() ? 'Write it as name@example.com.' : '';
  const pwBad = pw.value.length < 6 ? 'Use at least 6 characters.' : '';
  fieldError(email, $('email-help'), emailBad, '');
  fieldError(pw, $('password-help'), pwBad, 'At least 6 characters.');
  if (emailBad) { email.focus(); return false; }
  if (pwBad) { pw.focus(); return false; }
  return true;
}

// Supabase's own messages are clear but terse; add what to do next.
function explain(error) {
  const m = (error && error.message) || 'Something went wrong.';
  if (/invalid login credentials/i.test(m)) return 'That email and password do not match an account. Check both, or create an account.';
  if (/already registered/i.test(m)) return 'An account with that email already exists. Log in instead.';
  if (/email not confirmed/i.test(m)) return 'Confirm your email first: open the link Supabase sent you, then log in.';
  return m.endsWith('.') ? m : m + '.';
}

(async () => {
  let s;
  try { s = await loadSession(); } catch { s = { auth: false }; }
  if (!s.auth) { $('door').hidden = true; $('off').hidden = false; return; }
  if (s.session) { location.replace(nextUrl()); return; }

  ['tab-login', 'tab-signup'].forEach((id) => {
    $(id).addEventListener('click', () => setMode(id === 'tab-login' ? 'login' : 'signup'));
    $(id).addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      const other = id === 'tab-login' ? 'tab-signup' : 'tab-login';
      $(other).focus();
      setMode(other === 'tab-login' ? 'login' : 'signup');
    });
  });

  $('reveal').addEventListener('click', () => {
    const show = $('password').type === 'password';
    $('password').type = show ? 'text' : 'password';
    $('reveal').textContent = show ? 'Hide' : 'Show';
    $('reveal').setAttribute('aria-pressed', String(show));
  });

  $('auth-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!validate()) return;
    const btn = $('submit');
    btn.disabled = true;
    btn.setAttribute('aria-busy', 'true');
    setStatus(mode === 'login' ? 'Logging in…' : 'Creating your account…');
    const creds = { email: $('email').value.trim(), password: $('password').value };
    try {
      const { data, error } = mode === 'login'
        ? await s.supa.auth.signInWithPassword(creds)
        : await s.supa.auth.signUp(creds);
      if (error) { setStatus(explain(error), 'error'); return; }
      if (!data.session) { // sign-up with email confirmation switched on in Supabase
        setStatus('Account created. Open the confirmation link sent to ' + creds.email + ', then log in.', 'ok');
        setMode('login');
        return;
      }
      location.replace(nextUrl());
    } catch {
      setStatus('Supabase did not answer. Check your connection and try again.', 'error');
    } finally {
      btn.disabled = false;
      btn.removeAttribute('aria-busy');
    }
  });
})();
