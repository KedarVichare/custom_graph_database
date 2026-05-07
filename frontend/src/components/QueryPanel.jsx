import React, { useState, useEffect, useCallback } from 'react';
import { useGraphStore } from '../store/graphStore';
import { postQuery, getSchema } from '../api/client';

export default function QueryPanel() {
  const { setQueryResult, expandWithResult, setLoading, setError, isLoading, schema, setSchema, queryHistory } = useGraphStore();
  const [query, setQuery] = useState('');
  const [queryId, setQueryId] = useState('');
  const [isExpand, setIsExpand] = useState(false);
  const [showHistory, setShowHistory] = useState(false);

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
        }
      } catch (err) {
        setError(err.message);
      }
      setLoading(false);
    },
    [query, queryId, isExpand, setQueryResult, expandWithResult, setLoading, setError]
  );

  const handleTemplateSelect = (e) => {
    const qid = parseInt(e.target.value, 10);
    const tmpl = schema.find((s) => s.query_id === qid);
    if (tmpl) {
      setQuery(tmpl.example);
      setQueryId(String(tmpl.query_id));
    }
  };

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

      {queryHistory.length > 0 && (
        <div className="history-section">
          <button className="history-toggle" onClick={() => setShowHistory(!showHistory)}>
            History ({queryHistory.length}) {showHistory ? '\u25B2' : '\u25BC'}
          </button>
          {showHistory && (
            <div className="history-list">
              {queryHistory.map((h, i) => (
                <button
                  key={i}
                  className="history-item"
                  onClick={() => {
                    setQuery(h.query);
                    if (h.queryId) setQueryId(String(h.queryId));
                  }}
                >
                  <span className="history-query">{h.query.slice(0, 50)}</span>
                  <span className="history-meta">{h.nodeCount}n/{h.edgeCount}e</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
