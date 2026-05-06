import React, { useState } from 'react';
import { useGraphStore } from '../store/graphStore';

function formatValue(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  if (typeof value === 'number') return Number.isInteger(value) ? value : value.toFixed(4);
  if (Array.isArray(value)) return value.map(formatValue).join(', ');
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function MetricRow({ label, value, unit = '', highlight = false }) {
  if (value === null || value === undefined) return null;
  const display = formatValue(value);
  return (
    <div className={`metric-row ${highlight ? 'highlight' : ''}`}>
      <span className="metric-label">{label}</span>
      <span className="metric-value">
        {display}
        {unit && <span className="metric-unit">{unit}</span>}
      </span>
    </div>
  );
}

function AlgoTraceCard({ trace, index }) {
  const [open, setOpen] = useState(index === 0);
  return (
    <div className="algo-trace-card">
      <button className="trace-header" onClick={() => setOpen(!open)}>
        <span className="trace-algo">{trace.algo}</span>
        <span className="trace-time">{trace.time_ms?.toFixed(1)}ms</span>
        <span className="trace-toggle">{open ? '\u25B2' : '\u25BC'}</span>
      </button>
      {open && (
        <div className="trace-body">
          <MetricRow label="Time" value={trace.time_ms} unit="ms" />
          <MetricRow label="Nodes visited" value={trace.nodes_visited || trace.node_count} />
          <MetricRow label="Edges examined" value={trace.edges_examined} />
          <MetricRow label="Result count" value={trace.node_count} />
          <MetricRow label="Memory" value={trace.memory_bytes} unit="B" />
          {trace.recall !== undefined && <MetricRow label="Recall" value={trace.recall} highlight />}
          {trace.ndcg !== undefined && <MetricRow label="NDCG" value={trace.ndcg} highlight />}
          {trace.precision !== undefined && <MetricRow label="Precision" value={trace.precision} />}
        </div>
      )}
    </div>
  );
}

function ComparisonSection({ comparison }) {
  if (!comparison) return null;
  return (
    <div className="metrics-section">
      <h4>Algorithm Comparison</h4>
      <MetricRow label="Latency delta" value={comparison.delta_latency_ms} unit="ms" />
      <MetricRow label="Recall delta" value={comparison.delta_recall} highlight={Math.abs(comparison.delta_recall || 0) > 0.05} />
      <MetricRow label="Jaccard overlap" value={comparison.jaccard_overlap} />
      {comparison.metric_winners && (
        <div className="winners-grid">
          {(Array.isArray(comparison.metric_winners)
            ? comparison.metric_winners.map((w, i) => (
                <div key={w.metric || i} className="winner-row">
                  <span className="winner-metric">{w.metric}</span>
                  <span className={`winner-algo ${w.winner === 'tie' ? 'tie' : ''}`}>{w.winner}</span>
                </div>
              ))
            : Object.entries(comparison.metric_winners).map(([metric, winner]) => (
                <div key={metric} className="winner-row">
                  <span className="winner-metric">{metric}</span>
                  <span className={`winner-algo ${(typeof winner === 'string' && winner === 'tie') ? 'tie' : ''}`}>
                    {typeof winner === 'object' ? (winner.winner || JSON.stringify(winner)) : winner}
                  </span>
                </div>
              ))
          )}
        </div>
      )}
      {comparison.stability && (
        <div className="stability-block">
          <MetricRow label="Stability ready" value={comparison.stability.is_ready ? 'Yes' : 'No'} />
          {comparison.stability.primary_stddev_recall !== undefined && (
            <MetricRow label="Primary stddev(recall)" value={comparison.stability.primary_stddev_recall} />
          )}
          {comparison.stability.secondary_stddev_recall !== undefined && (
            <MetricRow label="Secondary stddev(recall)" value={comparison.stability.secondary_stddev_recall} />
          )}
        </div>
      )}
      {comparison.tradeoff !== undefined && (
        <MetricRow label="Tradeoff flag" value={comparison.tradeoff ? 'Yes' : 'No'} />
      )}
    </div>
  );
}

function QueryTraceSection({ queryTrace }) {
  if (!queryTrace) return null;
  return (
    <div className="metrics-section">
      <h4>Query Trace</h4>
      <MetricRow label="Backend compute" value={queryTrace.backend_compute_ms} unit="ms" />
      <MetricRow label="Serialization" value={queryTrace.serialization_ms} unit="ms" />
      <MetricRow label="Payload" value={queryTrace.payload_bytes} unit="B" />
      <MetricRow label="Result count" value={queryTrace.result_count} />
    </div>
  );
}

export default function MetricsPanel() {
  const { meta, rfNodes, rfEdges, expandedIds, error } = useGraphStore();
  const [collapsed, setCollapsed] = useState(false);

  if (!meta && !error) {
    return (
      <div className="metrics-panel empty">
        <p className="metrics-placeholder">Run a query to see metrics</p>
      </div>
    );
  }

  return (
    <div className={`metrics-panel ${collapsed ? 'collapsed' : ''}`}>
      <div className="panel-header" onClick={() => setCollapsed(!collapsed)}>
        <h2>Metrics</h2>
        <span className="collapse-btn">{collapsed ? '\u25B6' : '\u25BC'}</span>
      </div>

      {!collapsed && (
        <div className="metrics-body">
          {error && <div className="error-banner">{error}</div>}

          <div className="metrics-section">
            <h4>Graph Summary</h4>
            <MetricRow label="Nodes" value={rfNodes.length} />
            <MetricRow label="Edges" value={rfEdges.length} />
            <MetricRow label="Expanded nodes" value={expandedIds.size} />
          </div>

          {meta && (
            <>
              <div className="metrics-section">
                <h4>Query Info</h4>
                <MetricRow label="Type" value={meta.query_type} />
                <MetricRow label="Family" value={meta.algo_family} />
                <MetricRow label="Total time" value={meta.time_ms} unit="ms" />
                <MetricRow label="Node count" value={meta.node_count} />
                <MetricRow label="Edge count" value={meta.edge_count} />
                {meta.primary_algo && <MetricRow label="Primary algo" value={meta.primary_algo} />}
                {meta.secondary_algo && <MetricRow label="Secondary algo" value={meta.secondary_algo} />}
                {meta.ground_truth_count !== undefined && (
                  <MetricRow label="Ground truth size" value={meta.ground_truth_count} />
                )}
                {meta.ground_truth_clipped && (
                  <MetricRow label="GT clipped" value="Yes" highlight />
                )}
                {meta.ground_truth_k_used !== undefined && (
                  <MetricRow label="GT K used" value={meta.ground_truth_k_used} />
                )}
              </div>

              {meta.algo_traces?.length > 0 && (
                <div className="metrics-section">
                  <h4>Algorithm Traces</h4>
                  {meta.algo_traces.map((trace, i) => (
                    <AlgoTraceCard key={trace.algo || i} trace={trace} index={i} />
                  ))}
                </div>
              )}

              <ComparisonSection comparison={meta.algo_comparison} />
              <QueryTraceSection queryTrace={meta.query_trace} />

              {meta.metrics && (
                <div className="metrics-section">
                  <h4>Evaluation Metrics</h4>
                  {Object.entries(meta.metrics).map(([block, values]) => (
                    <div key={block} className="eval-block">
                      <h5>{block.replace(/_/g, ' ')}</h5>
                      {typeof values === 'object' && values !== null && !Array.isArray(values) ? (
                        Object.entries(values).map(([k, v]) => (
                          <MetricRow key={k} label={k} value={v} />
                        ))
                      ) : (
                        <MetricRow label={block} value={values} />
                      )}
                    </div>
                  ))}
                </div>
              )}

              {meta.path_count !== undefined && (
                <div className="metrics-section">
                  <h4>Path Info</h4>
                  <MetricRow label="Paths found" value={meta.path_count} />
                  <MetricRow label="Max depth used" value={meta.max_depth_used} />
                  {meta.depth_capped && <MetricRow label="Depth capped" value="Yes" highlight />}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
