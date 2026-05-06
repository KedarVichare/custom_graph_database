import React, { useState, useEffect } from 'react';
import { useReactFlow } from '@xyflow/react';
import { useGraphStore } from '../store/graphStore';
import { getEngineStats } from '../api/client';

export default function Toolbar() {
  const { fitView, zoomTo, setViewport } = useReactFlow();
  const { resetView, clearGraph, rfNodes, rfEdges, expandedIds } = useGraphStore();
  const [stats, setStats] = useState(null);
  const [showStats, setShowStats] = useState(false);

  useEffect(() => {
    getEngineStats().then(setStats).catch(() => {});
  }, []);

  const handleReset = () => {
    resetView();
    setTimeout(() => {
      setViewport({ x: 0, y: 0, zoom: 1 }, { duration: 300 });
      setTimeout(() => fitView({ padding: 0.2, duration: 300 }), 350);
    }, 50);
  };

  const handleClear = () => {
    clearGraph();
    setViewport({ x: 0, y: 0, zoom: 1 }, { duration: 200 });
  };

  const handleFitView = () => fitView({ padding: 0.2, duration: 300 });
  const handleZoomIn = () => zoomTo(1.5, { duration: 200 });
  const handleZoomOut = () => zoomTo(0.5, { duration: 200 });

  return (
    <div className="toolbar">
      <div className="toolbar-left">
        <button className="tool-btn reset-btn" onClick={handleReset} title="Reset to base graph, clear expansions, reset zoom">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M3 12a9 9 0 1 1 9 9"/><polyline points="3 3 3 12 12 12"/></svg>
          Reset View
        </button>
        <button className="tool-btn" onClick={handleClear} title="Clear entire graph">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
          Clear
        </button>
        <div className="tool-divider" />
        <button className="tool-btn" onClick={handleFitView} title="Fit graph in view">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
          Fit
        </button>
        <button className="tool-btn" onClick={handleZoomIn} title="Zoom in">+</button>
        <button className="tool-btn" onClick={handleZoomOut} title="Zoom out">-</button>
      </div>

      <div className="toolbar-center">
        <span className="graph-stat">{rfNodes.length} nodes</span>
        <span className="graph-stat">{rfEdges.length} edges</span>
        {expandedIds.size > 0 && (
          <span className="graph-stat expanded">+{expandedIds.size} expanded</span>
        )}
      </div>

      <div className="toolbar-right">
        <button className="tool-btn" onClick={() => setShowStats(!showStats)} title="Engine statistics">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M9 21V9"/></svg>
          Stats
        </button>
        {showStats && stats && (
          <div className="stats-popup">
            <h4>Engine Statistics</h4>
            <div className="stats-grid">
              {Object.entries(stats.graph || {}).map(([k, v]) => (
                <div key={k} className="stat-row">
                  <span>{k.replace(/_/g, ' ')}</span>
                  <span>{v?.toLocaleString() ?? 'N/A'}</span>
                </div>
              ))}
            </div>
            <h4>Algorithm Indexes</h4>
            <div className="stats-grid">
              {Object.entries(stats.algo_indexes || {}).map(([algo, info]) => (
                <div key={algo} className="stat-row">
                  <span>{algo}</span>
                  <span>{info.build_time_ms?.toFixed(0)}ms / {(info.index_size_bytes / 1024).toFixed(0)}KB</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
