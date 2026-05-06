import React, { useCallback, useRef } from 'react';
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  useReactFlow,
} from '@xyflow/react';
import { useGraphStore } from '../store/graphStore';
import { postQuery } from '../api/client';
import { nodeTypes } from './CustomNodes';
import Toolbar from './Toolbar';

const miniMapNodeColor = (node) => node.data?.color || '#64748b';

export default function GraphCanvas() {
  const { rfNodes, rfEdges, onNodesChange, onEdgesChange, expandWithResult, setLoading, setError, isLoading } = useGraphStore();
  const { fitView } = useReactFlow();
  const lastExpand = useRef(0);
  const expandingRef = useRef(false);

  const handleNodeClick = useCallback(
    async (_event, node) => {
      if (expandingRef.current) return;

      const now = Date.now();
      if (now - lastExpand.current < 1000) return;

      const data = node.data;
      if (!data) return;

      let query = '';
      let qid = null;

      if (data.nodeType === 'Person') {
        const email = data.email;
        if (email) {
          query = `EXPAND "${email}" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH`;
          qid = 1;
        }
      } else if (data.nodeType === 'Topic') {
        const label = data.label || data.topic_label;
        if (label) {
          query = `WHO_DISCUSSES "${label}"`;
          qid = 22;
        }
      } else if (data.nodeType === 'Thread') {
        const tid = data.id;
        if (tid) {
          query = `THREAD "${tid}"`;
          qid = 36;
        }
      } else if (data.nodeType === 'Email') {
        const eid = data.id;
        if (eid) {
          query = `CONVERSATION_TREE "${eid}"`;
          qid = 40;
        }
      } else if (data.nodeType === 'Keyword') {
        const kw = data.keyword || data.label;
        if (kw) {
          query = `FIND Email WHERE keyword = "${kw}" LIMIT 20`;
          qid = 19;
        }
      }

      if (!query) return;

      expandingRef.current = true;
      lastExpand.current = now;
      setLoading(true);
      setError(null);

      try {
        const result = await postQuery(query, qid);
        if (result.error) {
          setError(result.error);
        } else {
          expandWithResult(result.nodes || [], result.edges || [], result.meta, node.id);
          setTimeout(() => fitView({ padding: 0.3, duration: 400 }), 150);
        }
      } catch (err) {
        setError(err.message);
      }
      setLoading(false);
      expandingRef.current = false;
    },
    [expandWithResult, setLoading, setError, fitView]
  );

  return (
    <div className="graph-canvas">
      <Toolbar />
      {isLoading && (
        <div className="graph-loading-overlay">
          <div className="graph-spinner" />
          <span>Querying graph engine...</span>
        </div>
      )}
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={handleNodeClick}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.3 }}
        minZoom={0.05}
        maxZoom={4}
        defaultEdgeOptions={{ type: 'default' }}
        proOptions={{ hideAttribution: true }}
        nodesDraggable
        nodesConnectable={false}
      >
        <Background color="#1e293b" gap={30} size={1} />
        <Controls position="bottom-right" />
        <MiniMap
          nodeColor={miniMapNodeColor}
          maskColor="rgba(15, 23, 42, 0.7)"
          style={{ backgroundColor: '#1e293b' }}
          position="bottom-left"
        />
      </ReactFlow>
    </div>
  );
}
