// All calls go to /api/... In development Vite forwards them to FastAPI (see vite.config.js);
// in Docker, nginx forwards them (see nginx.conf). Set VITE_API_URL to call a backend elsewhere.
const BASE = import.meta.env.VITE_API_URL ?? ''

async function get(path) {
  const res = await fetch(`${BASE}${path}`)
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} on ${path}`)
  return res.json()
}

export const api = {
  health: () => get('/api/health'),
  config: () => get('/api/config'),
  fleet: () => get('/api/fleet'),
  engine: (id) => get(`/api/engines/${id}`),
}
