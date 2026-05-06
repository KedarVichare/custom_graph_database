import React, { useState, useEffect, useCallback } from 'react';
import { useGraphStore } from '../store/graphStore';
import { postQuery, getSchema } from '../api/client';

const FAMILY_LABELS = {
  hnsw: 'HNSW (Q1-Q10)',
  scann: 'ScaNN (Q11-Q18)',
  lsh: 'LSH (Q19-Q24)',
  annoy: 'Annoy (Q25-Q30)',
  index: 'Index (Q31-Q40)',
};

export default function QueryPanel() {
  const { setQueryResult, expandWithResult, setLoading, setError, isLoading, schema, setSchema, lastQuery, queryHistory } = useGraphStore();
  const [query, setQuery] = useState('');
  const [queryId, setQueryId] = useState('');
  const [selectedFamily, setSelectedFamily] = useState('all');
  const [isExpand, setIsExpand] = useState(false);
  const [showHistory, setShowHistory] = useState(false);

  useEffect(() => {
    getSchema()
      .then((data) => setSchema(data.queries || []))
      .catch(() => {});
  }, [setSchema]);

  const filteredSchema = selectedFamily === 'all'
    ? schema
    : schema.filter((q) => q.family === selectedFamily);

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

  const handleTemplateClick = (tmpl) => {
    setQuery(tmpl.example);
    setQueryId(String(tmpl.query_id));
  };

  return (
    <div className="query-panel">
      <div className="panel-header">
        <h2>Query Explorer</h2>
        <span className="badge">{schema.length} queries</span>
      </div>

      <form onSubmit={handleSubmit} className="query-form">
        <div className="input-group">
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder='e.g. EXPAND "ken.lay@enron.com" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH'
            rows={3}
            className="query-input"
          />
        </div>
        <div className="query-controls">
          <input
            type="number"
            min="1"
            max="40"
            value={queryId}
            onChange={(e) => setQueryId(e.target.value)}
            placeholder="Q#"
            className="qid-input"
            title="Query ID (1-40) — optional, ensures correct metric attribution"
          />
          <label className="expand-toggle" title="Add results to existing graph instead of replacing">
            <input type="checkbox" checked={isExpand} onChange={(e) => setIsExpand(e.target.checked)} />
            <span>Expand</span>
          </label>
          <button type="submit" disabled={isLoading || !query.trim()} className="run-btn">
            {isLoading ? 'Running...' : 'Run Query'}
          </button>
        </div>
      </form>

      <div className="template-section">
        <div className="family-tabs">
          <button
            className={`tab ${selectedFamily === 'all' ? 'active' : ''}`}
            onClick={() => setSelectedFamily('all')}
          >
            All
          </button>
          {Object.entries(FAMILY_LABELS).map(([key, label]) => (
            <button
              key={key}
              className={`tab ${selectedFamily === key ? 'active' : ''}`}
              onClick={() => setSelectedFamily(key)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="template-list">
          {filteredSchema.map((tmpl) => (
            <button
              key={tmpl.query_id}
              className="template-item"
              onClick={() => handleTemplateClick(tmpl)}
              title={tmpl.description}
            >
              <span className="template-qid">Q{tmpl.query_id}</span>
              <span className="template-text">{tmpl.template}</span>
              {tmpl.algo_pair && <span className="template-algo">{tmpl.algo_pair}</span>}
            </button>
          ))}
        </div>
      </div>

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
                  <span className="history-query">{h.query.slice(0, 60)}</span>
                  <span className="history-meta">{h.nodeCount}n / {h.edgeCount}e</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
