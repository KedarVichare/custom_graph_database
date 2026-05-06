import React from 'react';
import { ReactFlowProvider } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import GraphCanvas from './components/GraphCanvas';
import QueryPanel from './components/QueryPanel';
import MetricsPanel from './components/MetricsPanel';
import { useGraphStore } from './store/graphStore';
import './styles/index.css';

export default function App() {
  const { isLoading, error } = useGraphStore();

  return (
    <ReactFlowProvider>
      <div className="app-layout">
        <aside className="sidebar left-sidebar">
          <QueryPanel />
        </aside>
        <main className="main-area">
          {isLoading && <div className="loading-bar" />}
          {error && <div className="global-error">{error}</div>}
          <GraphCanvas />
        </main>
        <aside className="sidebar right-sidebar">
          <MetricsPanel />
        </aside>
      </div>
    </ReactFlowProvider>
  );
}
