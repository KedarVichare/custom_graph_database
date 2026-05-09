const BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
  return res.json();
}

export function postQuery(query, queryId = null) {
  const body = { query };
  if (queryId !== null) body.query_id = queryId;
  return request('/query', { method: 'POST', body: JSON.stringify(body) });
}

export function postNlQuery(text, runQuery = true) {
  return request('/nl_query', {
    method: 'POST',
    body: JSON.stringify({ text, run: runQuery }),
  });
}

export function getSchema() {
  return request('/schema');
}

export function getEngineStats() {
  return request('/engine/stats');
}

export function getHealth() {
  return request('/health');
}

export function getClipRate() {
  return request('/eval/clip-rate');
}

export function getStability(family, queryId) {
  return request(`/eval/stability/${family}/${queryId}`);
}
