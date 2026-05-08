import React from 'react';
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

function pickPrimaryTrace(meta) {
  if (!meta?.algo_traces?.length) return null;
  return meta.algo_traces[0];
}

function AlgoTraceCard({ trace, index }) {
  const isOpen = index === 0;
  return (
    <div className="algo-trace-card">
      <div className="trace-header">
        <span className="trace-algo">{trace.algo}</span>
        <span className="trace-time">{trace.time_ms?.toFixed(1)}ms</span>
      </div>
      {isOpen && (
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

export default function MetricsPanel() {
  const { meta, error, rfNodes, rfEdges, expandedIds } = useGraphStore();
  const primaryTrace = pickPrimaryTrace(meta);

  if (!meta && !error) {
    return (
      <div className="metrics-panel empty">
        <p className="metrics-placeholder">Run a query to see metrics</p>
      </div>
    );
  }

  return (
    <div className="metrics-panel">
      <div className="panel-header">
        <h2>Metrics</h2>
      </div>

      <div className="metrics-body">
        {error && <div className="error-banner">{error}</div>}

        <div className="metrics-section">
          <h4>Global Metrics</h4>
          <MetricRow label="Latency" value={meta?.time_ms} unit="ms" />
          <MetricRow label="Nodes visited" value={primaryTrace?.nodes_visited || primaryTrace?.node_count} />
          <MetricRow label="Edges examined" value={primaryTrace?.edges_examined} />
          <MetricRow label="Result count" value={meta?.query_trace?.result_count ?? meta?.node_count} />
          <MetricRow label="Algorithm" value={meta?.primary_algo || meta?.algo_family} />
          <MetricRow label="Payload size" value={meta?.query_trace?.payload_bytes} unit="B" />
        </div>

        <div className="metrics-section">
          <h4>Graph Summary</h4>
          <MetricRow label="Nodes" value={rfNodes.length} />
          <MetricRow label="Edges" value={rfEdges.length} />
          <MetricRow label="Expanded" value={expandedIds.size} />
        </div>

        {meta && (
          <>
            <div className="metrics-section">
              <h4>Query Info</h4>
              <MetricRow label="Type" value={meta.query_type} />
              <MetricRow label="Family" value={meta.algo_family} />
              <MetricRow label="Time" value={meta.time_ms} unit="ms" />
              <MetricRow label="Nodes returned" value={meta.node_count} />
              <MetricRow label="Edges returned" value={meta.edge_count} />
              {meta.primary_algo && <MetricRow label="Primary algo" value={meta.primary_algo} />}
              {meta.secondary_algo && <MetricRow label="Secondary algo" value={meta.secondary_algo} />}
              {meta.ground_truth_count !== undefined && (
                <MetricRow label="Ground truth" value={meta.ground_truth_count} />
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

            <ComparisonSection comparison={meta?.algo_comparison} />

            {meta.query_trace && (
              <div className="metrics-section">
                <h4>Query Trace</h4>
                <MetricRow label="Backend compute" value={meta.query_trace.backend_compute_ms} unit="ms" />
                <MetricRow label="Serialization" value={meta.query_trace.serialization_ms} unit="ms" />
                <MetricRow label="Payload" value={meta.query_trace.payload_bytes} unit="B" />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
