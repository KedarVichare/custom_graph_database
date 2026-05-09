import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { useGraphStore } from '../store/graphStore';
import { postQuery, postNlQuery, getSchema } from '../api/client';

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

const NL_SUGGESTIONS = [
  { label: 'Top 10 senders',        text: 'Who are the top 10 email senders?' },
  { label: 'Ken Lay contacts',       text: "Show me Ken Lay's direct contacts" },
  { label: 'Mutual contacts',        text: 'Who do Ken Lay and Jeff Skilling both know?' },
  { label: 'Bankruptcy emails',      text: 'Find emails about bankruptcy, limit 30' },
  { label: 'Path to Skilling',       text: 'What is the shortest path from Ken Lay to Jeff Skilling?' },
  { label: 'Most connected',         text: 'Who are the 10 most connected people?' },
  { label: 'Energy crisis experts',  text: 'Who are the top specialists in California Energy Crisis?' },
  { label: 'External contacts',      text: "Find Ken Lay's external contacts outside Enron" },
  { label: 'Similar to Ken Lay',     text: 'Find 10 people most similar to Ken Lay' },
  { label: 'Topic drifting threads', text: 'Show threads that changed topic, limit 15' },
  { label: 'Top topics',             text: 'What are the top 10 topics?' },
  { label: 'Forwarding network',     text: "Show Jeff Skilling's email forwarding network" },
  { label: 'Shredding evidence',     text: 'Find emails mentioning shredding, documents, auditors' },
  { label: 'Longest threads',        text: 'Show me the 10 longest email threads' },
  { label: 'Top generalists',        text: 'Who are the top 10 generalists in the network?' },
];

const MAX_HISTORY = 20;

function useNlHistory() {
  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(sessionStorage.getItem('nl_query_history') || '[]');
    } catch { return []; }
  });

  const addEntry = useCallback((entry) => {
    setHistory(prev => {
      const next = [entry, ...prev.filter(h => h.text !== entry.text)].slice(0, MAX_HISTORY);
      try { sessionStorage.setItem('nl_query_history', JSON.stringify(next)); } catch {}
      return next;
    });
  }, []);

  return [history, addEntry];
}

function NlSpinner() {
  return (
    <span className="nl-spinner" aria-hidden="true">
      <span /><span /><span />
    </span>
  );
}

function TranslationBadge({ query, queryId, explanation, usedLlm }) {
  const [copied, setCopied] = useState(false);

  const copy = () => {
    navigator.clipboard.writeText(query).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="nl-translation-badge">
      <div className="nl-tb-header">
        <span className="nl-tb-qid">Q{queryId}</span>
        <span className="nl-tb-source">{usedLlm ? '\u2726 LLM' : '\u2318 regex'}</span>
        <button className="nl-tb-copy" onClick={copy} title="Copy DSL query">
          {copied ? '\u2713' : '\u2398'}
        </button>
      </div>
      <code className="nl-tb-dsl">{query}</code>
      {explanation && (
        <p className="nl-tb-explain">{explanation}</p>
      )}
    </div>
  );
}

function NlHistoryList({ history, onSelect, onClear }) {
  if (!history.length) return null;
  return (
    <div className="nl-history">
      <div className="nl-history-header">
        <span>Recent</span>
        <button className="nl-history-clear" onClick={onClear}>clear</button>
      </div>
      <ul className="nl-history-list">
        {history.map((h, i) => (
          <li key={i}>
            <button className="nl-history-item" onClick={() => onSelect(h.text)}>
              <span className="nl-hi-text">{h.text}</span>
              <span className="nl-hi-meta">
                Q{h.queryId} &middot; {h.nodeCount}n
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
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

  const [mode, setMode] = useState('nl');
  const [query, setQuery] = useState('');
  const [queryId, setQueryId] = useState('');
  const [isExpand, setIsExpand] = useState(false);

  // NL mode state
  const [nlText, setNlText] = useState('');
  const [nlPhase, setNlPhase] = useState('idle');
  const [nlTranslation, setNlTranslation] = useState(null);
  const [nlError, setNlError] = useState(null);
  const [nlExpand, setNlExpand] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [nlHistory, addNlHistory] = useNlHistory();
  const nlTextareaRef = useRef(null);

  useEffect(() => {
    getSchema()
      .then((data) => setSchema(data.queries || []))
      .catch(() => {});
  }, [setSchema]);

  // DSL mode submit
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

  // NL mode submit
  const nlReset = () => {
    setNlPhase('idle');
    setNlTranslation(null);
    setNlError(null);
  };

  const runNlQuery = useCallback(async (inputText) => {
    const trimmed = (inputText || nlText).trim();
    if (!trimmed) return;

    nlReset();
    setNlPhase('translating');
    setLoading(true);
    setError(null);

    try {
      const result = await postNlQuery(trimmed);

      setNlTranslation({
        query:       result.structured_query,
        queryId:     result.query_id,
        explanation: result.explanation,
        usedLlm:     result.used_llm,
      });

      if (result.error && !result.nodes?.length) {
        setNlError(result.error);
        setError(result.error);
        setNlPhase('error');
        setLoading(false);
        return;
      }

      setNlPhase('running');

      const nodes = result.nodes || [];
      const edges = result.edges || [];
      const resultMeta = result.meta || {};

      if (nlExpand) {
        expandWithResult(nodes, edges, resultMeta);
      } else {
        setQueryResult(nodes, edges, resultMeta, result.structured_query, result.query_id);
        const fullNodes = includeMissingNodes(nodes, edges);
        const rootId = getQuerySeedId(result.structured_query, fullNodes);
        if (rootId) setActiveNode(rootId);
      }

      addNlHistory({
        text:      trimmed,
        queryId:   result.query_id,
        query:     result.structured_query,
        nodeCount: nodes.length,
        edgeCount: edges.length,
        ts:        Date.now(),
      });

      setNlPhase('done');
    } catch (err) {
      setNlError(err.message);
      setError(err.message);
      setNlPhase('error');
    }

    setLoading(false);
  }, [nlText, nlExpand, setQueryResult, expandWithResult, setLoading, setError, setActiveNode, addNlHistory]);

  const handleNlSubmit = (e) => {
    e.preventDefault();
    runNlQuery(nlText);
  };

  const handleNlKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      runNlQuery(nlText);
    }
  };

  const handleSuggestion = (suggestion) => {
    setNlText(suggestion.text);
    setTimeout(() => runNlQuery(suggestion.text), 80);
  };

  const handleHistorySelect = (t) => {
    setNlText(t);
    setShowHistory(false);
    setTimeout(() => runNlQuery(t), 80);
  };

  const nlBusy = nlPhase === 'translating' || nlPhase === 'running' || isLoading;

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
      <div className="query-mode-tabs">
        <button
          type="button"
          className={`query-mode-tab ${mode === 'nl' ? 'active' : ''}`}
          onClick={() => setMode('nl')}
        >
          Natural Language
        </button>
        <button
          type="button"
          className={`query-mode-tab ${mode === 'dsl' ? 'active' : ''}`}
          onClick={() => setMode('dsl')}
        >
          DSL
        </button>
      </div>

      {mode === 'nl' ? (
        <>
          <form className="nl-form" onSubmit={handleNlSubmit}>
            <div className={`nl-input-wrap ${nlBusy ? 'busy' : ''} ${nlPhase === 'error' ? 'has-error' : ''}`}>
              <textarea
                ref={nlTextareaRef}
                className="nl-textarea"
                value={nlText}
                onChange={(e) => { setNlText(e.target.value); if (nlPhase !== 'idle') nlReset(); }}
                onKeyDown={handleNlKeyDown}
                placeholder="e.g. Who are the top 10 email senders?"
                rows={2}
                disabled={nlBusy}
                autoComplete="off"
                spellCheck="false"
              />
              <div className="nl-input-footer">
                <label className="nl-expand-toggle" title="Merge results into current graph">
                  <input
                    type="checkbox"
                    checked={nlExpand}
                    onChange={(e) => setNlExpand(e.target.checked)}
                    disabled={nlBusy}
                  />
                  <span>Expand</span>
                </label>
                <button
                  type="submit"
                  className={`nl-run-btn ${nlBusy ? 'running' : ''}`}
                  disabled={nlBusy || !nlText.trim()}
                >
                  {nlBusy ? <NlSpinner /> : <span>Run {'\u21B5'}</span>}
                </button>
              </div>
            </div>
          </form>

          {nlPhase === 'translating' && (
            <div className="nl-status translating">Interpreting your question{'\u2026'}</div>
          )}
          {nlPhase === 'running' && nlTranslation && (
            <div className="nl-status running">Executing Q{nlTranslation.queryId}{'\u2026'}</div>
          )}
          {nlPhase === 'done' && nlTranslation && (
            <div className="nl-status done">
              {'\u2713'} {nlTranslation.queryId && `Q${nlTranslation.queryId} \u00b7 `}
              {rfNodes.length} nodes returned
            </div>
          )}
          {nlPhase === 'error' && (
            <div className="nl-status error">{nlError}</div>
          )}

          {nlTranslation && (
            <TranslationBadge
              query={nlTranslation.query}
              queryId={nlTranslation.queryId}
              explanation={nlTranslation.explanation}
              usedLlm={nlTranslation.usedLlm}
            />
          )}

          <div className="nl-chips-section">
            <div className="nl-chips-label">Try</div>
            <div className="nl-chips">
              {NL_SUGGESTIONS.map((s) => (
                <button
                  key={s.label}
                  className="nl-chip"
                  onClick={() => handleSuggestion(s)}
                  disabled={nlBusy}
                  type="button"
                >
                  {s.label}
                </button>
              ))}
            </div>
          </div>

          {nlHistory.length > 0 && (
            <div className="nl-history-section">
              <button
                className="nl-history-toggle"
                onClick={() => setShowHistory(!showHistory)}
                type="button"
              >
                History ({nlHistory.length}) {showHistory ? '\u25B2' : '\u25BC'}
              </button>
              {showHistory && (
                <NlHistoryList
                  history={nlHistory}
                  onSelect={handleHistorySelect}
                  onClear={() => {
                    sessionStorage.removeItem('nl_query_history');
                    window.location.reload();
                  }}
                />
              )}
            </div>
          )}
        </>
      ) : (
        <form onSubmit={handleSubmit} className="query-form">
          <select className="template-select" onChange={handleTemplateSelect} defaultValue="">
            <option value="" disabled>Pick a query template...</option>
            {schema.map((t) => (
              <option key={t.query_id} value={t.query_id}>
                Q{t.query_id} {'\u2014'} {t.template.slice(0, 50)}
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
      )}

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
