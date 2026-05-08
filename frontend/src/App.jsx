import React, { useState } from 'react';
import { ReactFlowProvider } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import GraphCanvas from './components/GraphCanvas';
import QueryPanel from './components/QueryPanel';
import MetricsPanel from './components/MetricsPanel';
import NodeDetailsPanel from './components/NodeDetailsPanel';
import { useGraphStore } from './store/graphStore';
import './styles/index.css';

export default function App() {
  const { isLoading, error, activeNodeId } = useGraphStore();
  const [leftOpen, setLeftOpen] = useState(true);
  const [bottomOpen, setBottomOpen] = useState(true);

  return (
    <ReactFlowProvider>
      <div className="app-layout">
        <div className="workspace-row">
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
          {activeNodeId && (
            <aside className="sidebar right-sidebar right-panel">
              <NodeDetailsPanel />
            </aside>
          )}
        </div>
        <aside className={`bottom-panel ${bottomOpen ? '' : 'collapsed'}`}>
          {bottomOpen ? (
            <>
              <button className="bottom-panel-toggle" onClick={() => setBottomOpen(false)} title="Collapse metrics panel">&darr;</button>
              <MetricsPanel />
            </>
          ) : (
            <button className="bottom-panel-tab" onClick={() => setBottomOpen(true)} title="Open metrics panel">
              <span>Metrics</span>
              <span>&uarr;</span>
            </button>
          )}
        </aside>
      </div>
    </ReactFlowProvider>
  );
}
