import React, { useState } from 'react';
import { ReactFlowProvider } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import GraphCanvas from './components/GraphCanvas';
import QueryPanel from './components/QueryPanel';
import MetricsPanel from './components/MetricsPanel';
import { useGraphStore } from './store/graphStore';
import './styles/index.css';

export default function App() {
  const { isLoading, error } = useGraphStore();
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);

  return (
    <ReactFlowProvider>
      <div className="app-layout">
        <aside className={`sidebar left-sidebar ${leftOpen ? '' : 'collapsed'}`}>
          {leftOpen ? (
            <>
              <button className="sidebar-toggle left" onClick={() => setLeftOpen(false)} title="Collapse query panel">&lsaquo;</button>
              <QueryPanel />
            </>
          ) : (
            <button className="sidebar-tab left" onClick={() => setLeftOpen(true)} title="Open query panel">
              <span>Query</span>
            </button>
          )}
        </aside>
        <main className="main-area">
          {isLoading && <div className="loading-bar" />}
          {error && <div className="global-error">{error}</div>}
          <GraphCanvas />
        </main>
        <aside className={`sidebar right-sidebar ${rightOpen ? '' : 'collapsed'}`}>
          {rightOpen ? (
            <>
              <button className="sidebar-toggle right" onClick={() => setRightOpen(false)} title="Collapse metrics panel">&rsaquo;</button>
              <MetricsPanel />
            </>
          ) : (
            <button className="sidebar-tab right" onClick={() => setRightOpen(true)} title="Open metrics panel">
              <span>Metrics</span>
            </button>
          )}
        </aside>
      </div>
    </ReactFlowProvider>
  );
}
