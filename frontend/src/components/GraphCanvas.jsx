import React, { useCallback, useMemo, useRef } from 'react';
import {
  ReactFlow,
  Background,
  Controls,
  useReactFlow,
} from '@xyflow/react';
import { useGraphStore } from '../store/graphStore';
import { postQuery } from '../api/client';
import { nodeTypes } from './CustomNodes';
import Toolbar from './Toolbar';

export default function GraphCanvas() {
  const { rfNodes, rfEdges, onNodesChange, onEdgesChange, expandWithResult, setLoading, setError, isLoading, setActiveNode, setActiveEdge, setExpansionPage, emailSubgraph } = useGraphStore();
  const { fitView, setCenter } = useReactFlow();
  const lastExpand = useRef(0);
  const expandingRef = useRef(false);

  const focusIds = useMemo(() => {
    if (!emailSubgraph.active) return null;
    const ids = new Set(emailSubgraph.nodeIds || []);
    if (emailSubgraph.anchorId) ids.add(emailSubgraph.anchorId);
    return ids;
  }, [emailSubgraph]);

  const displayNodes = useMemo(() => (
    focusIds
      ? rfNodes.map((n) => (focusIds.has(n.id) ? n : { ...n, className: 'rf-dim' }))
      : rfNodes
  ), [rfNodes, focusIds]);

  const displayEdges = useMemo(() => (
    focusIds
      ? rfEdges.map((e) => ((emailSubgraph.edgeIds?.has(e.id)) ? e : { ...e, className: 'rf-dim-edge' }))
      : rfEdges
  ), [rfEdges, focusIds, emailSubgraph.edgeIds]);

  const handleNodeClick = useCallback(
    (_event, node) => {
      if (node?.data?.pagerDir) {
        setExpansionPage(node.data.parentId, node.data.page);
        return;
      }
      setActiveNode(node.id);
    },
    [setActiveNode, setExpansionPage]
  );

  const handleEdgeClick = useCallback(
    (_event, edge) => {
      setActiveEdge(edge.id);
    },
    [setActiveEdge]
  );

  const handleNodeDoubleClick = useCallback(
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
        if (email) { query = `EXPAND "${email}" DEPTH 1 EDGE_TYPE COMMUNICATES_WITH`; qid = 1; }
      } else if (data.nodeType === 'Topic') {
        const label = data.label || data.topic_label;
        if (label) { query = `WHO_DISCUSSES "${label}"`; qid = 22; }
      } else if (data.nodeType === 'Thread') {
        const tid = data.id;
        if (tid) { query = `THREAD "${tid}"`; qid = 36; }
      } else if (data.nodeType === 'Email') {
        const eid = data.id;
        if (eid) { query = `CONVERSATION_TREE "${eid}"`; qid = 40; }
      } else if (data.nodeType === 'Keyword') {
        const kw = data.keyword || data.label;
        if (kw) { query = `FIND Email WHERE keyword = "${kw}" LIMIT 20`; qid = 19; }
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
          const px = node.position?.x ?? 0;
          const py = node.position?.y ?? 0;
          setTimeout(() => setCenter(px + 26, py + 80, { zoom: 0.8, duration: 400 }), 150);
        }
      } catch (err) {
        setError(err.message);
      }
      setLoading(false);
      expandingRef.current = false;
    },
    [expandWithResult, setLoading, setError, setCenter]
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
        nodes={displayNodes}
        edges={displayEdges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={handleNodeClick}
        onNodeDoubleClick={handleNodeDoubleClick}
        onEdgeClick={handleEdgeClick}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.3 }}
        minZoom={0.05}
        maxZoom={4}
        defaultEdgeOptions={{ type: 'smoothstep' }}
        proOptions={{ hideAttribution: true }}
        nodesDraggable
        nodesConnectable={false}
      >
        <Background color="#e2e8f0" gap={24} size={1} />
        <Controls position="bottom-right" />
      </ReactFlow>
    </div>
  );
}
