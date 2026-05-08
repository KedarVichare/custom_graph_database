import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { useGraphStore } from '../store/graphStore';
import { postQuery, getSchema } from '../api/client';

function extractQuotedTerms(text) {
  if (!text) return [];
  const matches = text.match(/"([^"]+)"/g) || [];
  return matches.map((m) => m.slice(1, -1)).filter(Boolean);
}

function normalizeTerm(value) {
  return String(value || '').trim().toLowerCase();
}

function getQuerySeedId(queryText, nodes = []) {
  if (!nodes.length) return null;
  const terms = extractQuotedTerms(queryText);
  if (!terms.length) return nodes[0].id;

  const normalizedTerms = terms.map(normalizeTerm);
  for (const term of normalizedTerms) {
    const match = nodes.find((n) => {
      const email = normalizeTerm(n.email || n.data?.email);
      const label = normalizeTerm(n.label || n.topic_label || n.name || n.data?.label || n.data?.name);
      const id = normalizeTerm(n.id);
      if (term === email || term === label || term === id) return true;
      if (email && email.includes(term)) return true;
      if (label && label.includes(term)) return true;
      if (id && (id.includes(term) || id.endsWith(term))) return true;
      return false;
    });
    if (match) return match.id;
  }

  return nodes[0].id;
}

function includeMissingNodes(apiNodes = [], apiEdges = []) {
  const knownIds = new Set(apiNodes.map((n) => n.id));
  const needed = new Map();

  for (const e of apiEdges) {
    for (const eid of [e.source, e.target]) {
      if (!knownIds.has(eid) && !needed.has(eid)) {
        const email = eid.startsWith('p_') ? eid.slice(2) : eid;
        needed.set(eid, {
          id: eid,
          type: 'Person',
          email,
          name: email,
        });
      }
    }
  }

  return [...apiNodes, ...needed.values()];
}

function getInitials(label) {
  if (!label) return '?';
  const cleaned = String(label).replace(/[^a-zA-Z0-9@.\s]/g, ' ').trim();
  if (!cleaned) return '?';
  const parts = cleaned.split(/\s+/).filter(Boolean);
  if (parts.length === 1) {
    const token = parts[0];
    if (token.includes('@')) return token[0].toUpperCase();
    return token.slice(0, 2).toUpperCase();
  }
  return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
}

export default function QueryPanel() {
  const {
    setQueryResult,
    expandWithResult,
    setLoading,
    setError,
    isLoading,
    schema,
    setSchema,
    meta,
    setActiveNode,
    rfNodes,
    rfEdges,
    activeNodeId,
    expansionPages,
  } = useGraphStore();
  const [query, setQuery] = useState('');
  const [queryId, setQueryId] = useState('');
  const [isExpand, setIsExpand] = useState(false);

  useEffect(() => {
    getSchema()
      .then((data) => setSchema(data.queries || []))
      .catch(() => {});
  }, [setSchema]);

  const handleSubmit = useCallback(
    async (e) => {
      e.preventDefault();
      if (!query.trim()) return;
      setLoading(true);
      setError(null);
      try {
        const qid = queryId ? parseInt(queryId, 10) : null;
        const result = await postQuery(query.trim(), qid);
        if (result.error) {
          setError(result.error);
          setLoading(false);
          return;
        }
        if (isExpand) {
          expandWithResult(result.nodes || [], result.edges || [], result.meta);
        } else {
          setQueryResult(result.nodes || [], result.edges || [], result.meta, query.trim(), qid);
          const fullNodes = includeMissingNodes(result.nodes || [], result.edges || []);
          const rootId = getQuerySeedId(query.trim(), fullNodes);
          if (rootId) setActiveNode(rootId);
        }
      } catch (err) {
        setError(err.message);
      }
      setLoading(false);
    },
    [query, queryId, isExpand, setQueryResult, expandWithResult, setLoading, setError, setActiveNode]
  );

  const handleTemplateSelect = (e) => {
    const qid = parseInt(e.target.value, 10);
    const tmpl = schema.find((s) => s.query_id === qid);
    if (tmpl) {
      setQuery(tmpl.example);
      setQueryId(String(tmpl.query_id));
    }
  };

  const contactItems = useMemo(() => {
    if (!activeNodeId) return [];
    const nodeById = new Map(rfNodes.map((n) => [n.id, n]));
    const paged = expansionPages[activeNodeId];
    const neighborIds = new Set();

    if (paged?.currentChildIds?.size) {
      for (const cid of paged.currentChildIds) neighborIds.add(cid);
    } else {
      rfEdges.forEach((edge) => {
        if (edge.source === activeNodeId) neighborIds.add(edge.target);
        if (edge.target === activeNodeId) neighborIds.add(edge.source);
      });
    }

    return [...neighborIds]
      .map((id) => nodeById.get(id))
      .filter((n) => n)
      .map((n) => ({
        id: n.id,
        name: n.data?.name || n.data?.label || n.data?.email || n.id,
        email: n.data?.email,
      }));
  }, [activeNodeId, rfNodes, rfEdges, expansionPages]);

  const parentNode = useMemo(() => (
    rfNodes.find((node) => node.id === activeNodeId)
  ), [rfNodes, activeNodeId]);

  const activePage = activeNodeId ? expansionPages[activeNodeId] : null;
  const totalCount = activePage?.total ?? contactItems.length;
  const shownCount = activePage?.currentChildIds?.size ?? contactItems.length;

  return (
    <div className="query-panel">
      <div className="panel-header">
        <h2>Query</h2>
      </div>

      <form onSubmit={handleSubmit} className="query-form">
        <select className="template-select" onChange={handleTemplateSelect} defaultValue="">
          <option value="" disabled>Pick a query template...</option>
          {schema.map((t) => (
            <option key={t.query_id} value={t.query_id}>
              Q{t.query_id} — {t.template.slice(0, 50)}
            </option>
          ))}
        </select>
        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder='e.g. EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH'
          rows={3}
          className="query-input"
        />
        <div className="query-controls">
          <input
            type="number"
            min="1"
            max="40"
            value={queryId}
            onChange={(e) => setQueryId(e.target.value)}
            placeholder="Q#"
            className="qid-input"
            title="Query ID (1-40)"
          />
          <label className="expand-toggle" title="Add results to existing graph">
            <input type="checkbox" checked={isExpand} onChange={(e) => setIsExpand(e.target.checked)} />
            <span>Expand</span>
          </label>
          <button type="submit" disabled={isLoading || !query.trim()} className="run-btn">
            {isLoading ? 'Running...' : 'Run Query'}
          </button>
        </div>
      </form>

      <div className="contacts-panel">
        <div className="contacts-header">
          <h3>Contacts ({shownCount} of {totalCount})</h3>
        </div>
        <div className="contacts-list" role="list">
          {parentNode ? (
            <div className="contact-parent">
              <div className="contact-parent-label">Parent</div>
              <div className="contact-item active">
                <div className="contact-avatar">{getInitials(parentNode.data?.name || parentNode.data?.label || parentNode.data?.email || parentNode.id)}</div>
                <div className="contact-main">
                  <div className="contact-name">
                    {parentNode.data?.name || parentNode.data?.label || parentNode.data?.email || parentNode.id}
                  </div>
                </div>
              </div>
              <div className="contact-parent-label">Children</div>
            </div>
          ) : null}
          {contactItems.length === 0 ? (
            <div className="contacts-empty">No contacts found</div>
          ) : (
            contactItems.map((contact) => (
              <button
                key={contact.id}
                type="button"
                className={`contact-item ${contact.id === activeNodeId ? 'active' : ''}`}
                onClick={() => setActiveNode(contact.id)}
              >
                <div className="contact-avatar">{getInitials(contact.name || contact.email)}</div>
                <div className="contact-main">
                  <div className="contact-name">{contact.name}</div>
                </div>
              </button>
            ))
          )}
        </div>
      </div>

      {meta?.path && (
        <div className="path-outline">
          <div className="path-summary">
            <span>{meta.path.exists ? `${meta.path.hops} hops` : 'No path found'}</span>
            <span>{meta.path.intermediary_count} bridges</span>
          </div>
          <div className="path-metrics">
            <span>Strongest {meta.path.strongest_edge?.weight ?? 0}</span>
            <span>Weakest {meta.path.weakest_edge?.weight ?? 0}</span>
            <span>Avg {meta.path.average_edge_weight ?? 0}</span>
          </div>
          <div className="path-steps">
            {(meta.path.steps || []).map((step) => (
              <button
                key={step.node_id}
                className={`path-step ${step.role?.toLowerCase() || ''}`}
                onClick={() => setActiveNode(step.node_id)}
                type="button"
              >
                <span className="path-step-index">{step.index + 1}</span>
                <span className="path-step-main">
                  <span className="path-step-name">{step.name}</span>
                  <span className="path-step-email">{step.email}</span>
                </span>
                <span className="path-step-role">{step.role}</span>
                {step.weight_to_next !== null && step.weight_to_next !== undefined && (
                  <span className="path-step-weight">w {step.weight_to_next}</span>
                )}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
