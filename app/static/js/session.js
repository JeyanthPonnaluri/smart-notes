// Shared by every page: is Supabase login on, who is signed in, and an API helper
// that sends the access token. With login off (no .env) everything works without one.

let pending = null;

export function loadSession() {
  pending ??= (async () => {
    const cfg = await fetch('/config').then((r) => r.json()).catch(() => ({ auth: false }));
    if (!cfg.auth) return { auth: false, supa: null, session: null };
    const { createClient } = await import('https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm');
    const supa = createClient(cfg.supabase_url, cfg.supabase_anon_key);
    const { data } = await supa.auth.getSession();
    return { auth: true, supa, session: data.session };
  })();
  return pending;
}

export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

export async function api(path, options = {}) {
  const s = await loadSession();
  const headers = { 'Content-Type': 'application/json' };
  if (s.auth) {
    const { data } = await s.supa.auth.getSession(); // refreshed token, if it expired
    if (data.session) headers.Authorization = 'Bearer ' + data.session.access_token;
  }
  let res;
  try {
    res = await fetch(path, { ...options, headers });
  } catch {
    throw new ApiError('The server did not answer. Check that uvicorn is still running.', 0);
  }
  if (res.status === 401 && s.auth) {
    location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
    throw new ApiError('Your session ended. Log in again.', 401);
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = body.detail || (body.details && body.details[0] && body.details[0].msg) || res.statusText;
    throw new ApiError(String(detail).replace(/^Value error, /, ''), res.status);
  }
  return body;
}
