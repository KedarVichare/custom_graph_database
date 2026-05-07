import { create } from 'zustand';

const NODE_COLORS = {
  Person: '#6366f1',
  Email: '#f59e0b',
  Topic: '#10b981',
  Thread: '#8b5cf6',
  Keyword: '#ec4899',
  Org: '#64748b',
  default: '#94a3b8',
};

const V_GAP = 160;
const H_GAP = 170;

function getNodeLabel(node) {
  const t = node.type;
  if (t === 'Person') return node.name || node.email || node.id;
  if (t === 'Email') return node.subject?.slice(0, 30) || node.id;
  if (t === 'Topic') return node.label || node.topic_label || node.id;
  if (t === 'Thread') return `Thread (${node.size || '?'})`;
  if (t === 'Keyword') return node.keyword || node.label || node.id;
  if (t === 'Org') return node.name || node.domain || node.id;
  return node.label || node.name || node.id;
}

function getNodeSublabel(node) {
  const t = node.type;
  if (t === 'Person') return node.email || node.domain || '';
  if (t === 'Email') return node.sender || '';
  if (t === 'Topic') return `${node.email_count ?? '?'} emails`;
  if (t === 'Thread') return node.dominant_topic || '';
  if (t === 'Keyword') return `${node.email_count ?? '?'} emails`;
  return '';
}

function makeRfNode(node, position, extra = {}) {
  return {
    id: node.id,
    type: 'graphNode',
    position,
    data: {
      ...node,
      label: getNodeLabel(node),
      sublabel: getNodeSublabel(node),
      nodeType: node.type,
      color: NODE_COLORS[node.type] || NODE_COLORS.default,
      ...extra,
    },
  };
}

/**
 * Collect every node ID referenced in edges but missing from the node list.
 * Build synthetic placeholder nodes for them so the graph stays connected.
 */
function fillMissingNodes(apiNodes, apiEdges) {
  const knownIds = new Set(apiNodes.map((n) => n.id));
  const needed = new Map();

  for (const e of apiEdges) {
    for (const eid of [e.source, e.target]) {
      if (!knownIds.has(eid) && !needed.has(eid)) {
        const email = eid.startsWith('p_') ? eid.slice(2) : eid;
        needed.set(eid, {
          id: eid,
          type: 'Person',
          email,
          name: email,
        });
      }
    }
  }

  return [...apiNodes, ...needed.values()];
}

/**
 * Tree layout: root at top, children below, using BFS from the hub node.
 */
function treeLayout(allNodes, apiEdges, centerX = 0, startY = 0) {
  if (allNodes.length === 0) return [];
  if (allNodes.length === 1) {
    return [makeRfNode(allNodes[0], { x: centerX, y: startY })];
  }

  const nodeMap = new Map(allNodes.map((n) => [n.id, n]));
  const nodeIds = new Set(allNodes.map((n) => n.id));

  const adj = new Map();
  for (const edge of apiEdges) {
    const s = edge.source, t = edge.target;
    if (!nodeIds.has(s) || !nodeIds.has(t)) continue;
    if (!adj.has(s)) adj.set(s, new Set());
    if (!adj.has(t)) adj.set(t, new Set());
    adj.get(s).add(t);
    adj.get(t).add(s);
  }

  // Pick root: node with most connections (hub) — this will be the query subject
  let rootId = allNodes[0].id;
  let maxDeg = -1;
  for (const [nid, neighbors] of adj) {
    if (neighbors.size > maxDeg) { maxDeg = neighbors.size; rootId = nid; }
  }

  // If no edges matched at all, just put first node as root, rest as children
  if (adj.size === 0) {
    const positioned = [makeRfNode(allNodes[0], { x: centerX, y: startY })];
    const children = allNodes.slice(1);
    const totalW = (children.length - 1) * H_GAP;
    const sx = centerX - totalW / 2;
    children.forEach((node, i) => {
      positioned.push(makeRfNode(node, { x: sx + i * H_GAP, y: startY + V_GAP }));
    });
    return positioned;
  }

  // BFS from root
  const levelMap = new Map();
  const visited = new Set([rootId]);
  const queue = [{ id: rootId, depth: 0 }];
  levelMap.set(0, [rootId]);

  while (queue.length > 0) {
    const { id, depth } = queue.shift();
    for (const nid of (adj.get(id) || [])) {
      if (visited.has(nid)) continue;
      visited.add(nid);
      const d = depth + 1;
      if (!levelMap.has(d)) levelMap.set(d, []);
      levelMap.get(d).push(nid);
      queue.push({ id: nid, depth: d });
    }
  }

  // Orphans
  for (const node of allNodes) {
    if (!visited.has(node.id)) {
      if (!levelMap.has(1)) levelMap.set(1, []);
      levelMap.get(1).push(node.id);
      visited.add(node.id);
    }
  }

  const positioned = [];
  const sortedLevels = [...levelMap.entries()].sort((a, b) => a[0] - b[0]);

  for (const [depth, ids] of sortedLevels) {
    const totalW = (ids.length - 1) * H_GAP;
    const sx = centerX - totalW / 2;
    const y = startY + depth * V_GAP;
    ids.forEach((nid, i) => {
      const node = nodeMap.get(nid);
      if (node) positioned.push(makeRfNode(node, { x: sx + i * H_GAP, y }));
    });
  }

  return positioned;
}

function buildEdges(apiEdges, knownNodeIds) {
  const seen = new Set();
  return apiEdges
    .filter((e) => {
      if (knownNodeIds && (!knownNodeIds.has(e.source) || !knownNodeIds.has(e.target))) return false;
      const key = e.id || `${e.source}-${e.target}-${e.type}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .map((e) => ({
      id: e.id || `${e.source}-${e.target}-${e.type}`,
      source: e.source,
      target: e.target,
      type: 'smoothstep',
      animated: false,
      label: e.type?.replace(/_/g, ' ') || '',
      style: { stroke: '#b0b8c8', strokeWidth: 1.5 },
      labelStyle: { fontSize: 9, fill: '#64748b', fontWeight: 500 },
      labelBgStyle: { fill: '#ffffff', fillOpacity: 0.9 },
      labelBgPadding: [4, 2],
      data: { ...e },
    }));
}

export const useGraphStore = create((set, get) => ({
  rfNodes: [],
  rfEdges: [],
  baseNodes: [],
  baseEdges: [],
  baseApiNodes: [],
  baseApiEdges: [],
  expandedIds: new Set(),
  expansionMap: {},
  activeNodeId: null,

  lastQuery: '',
  lastQueryId: null,
  queryHistory: [],
  isLoading: false,
  error: null,
  meta: null,
  schema: [],

  setSchema: (schema) => set({ schema }),
  setLoading: (v) => set({ isLoading: v }),
  setError: (e) => set({ error: e }),

  setQueryResult: (apiNodes, apiEdges, meta, query, queryId) => {
    const allNodes = fillMissingNodes(apiNodes, apiEdges);
    const allNodeIds = new Set(allNodes.map((n) => n.id));
    const rfNodes = treeLayout(allNodes, apiEdges);
    const rfEdges = buildEdges(apiEdges, allNodeIds);

    set((state) => ({
      rfNodes,
      rfEdges,
      baseNodes: rfNodes,
      baseEdges: rfEdges,
      baseApiNodes: allNodes,
      baseApiEdges: apiEdges,
      expandedIds: new Set(),
      expansionMap: {},
      activeNodeId: null,
      meta,
      lastQuery: query,
      lastQueryId: queryId,
      error: meta?.error || null,
      queryHistory: [
        { query, queryId, timestamp: Date.now(), nodeCount: allNodes.length, edgeCount: apiEdges.length },
        ...state.queryHistory.slice(0, 19),
      ],
    }));
  },

  expandWithResult: (newApiNodes, newApiEdges, meta, anchorNodeId) => {
    const state = get();
    const existingNodeIds = new Set(state.rfNodes.map((n) => n.id));

    const allNewNodes = fillMissingNodes(newApiNodes, newApiEdges);
    const freshNodes = allNewNodes.filter((n) => !existingNodeIds.has(n.id));

    const existingEdgeIds = new Set(state.rfEdges.map((e) => e.id));
    const freshEdges = newApiEdges.filter(
      (e) => !existingEdgeIds.has(e.id || `${e.source}-${e.target}-${e.type}`)
    );

    if (freshNodes.length === 0) {
      set({ meta, activeNodeId: anchorNodeId });
      return;
    }

    const anchor = state.rfNodes.find((n) => n.id === anchorNodeId);
    const cx = anchor?.position?.x ?? 0;
    const cy = (anchor?.position?.y ?? 0) + V_GAP;

    const totalW = (freshNodes.length - 1) * H_GAP;
    const sx = cx - totalW / 2;

    const existingPositions = {};
    state.rfNodes.forEach((n) => { existingPositions[n.id] = n.position; });

    const laidOut = freshNodes.map((node, i) => {
      const existing = existingPositions[node.id];
      if (existing) return makeRfNode(node, existing);
      return makeRfNode(node, { x: sx + i * H_GAP, y: cy });
    });

    const allKnownIds = new Set([...existingNodeIds, ...freshNodes.map((n) => n.id)]);
    const builtEdges = buildEdges(freshEdges, allKnownIds);

    const newExpandedIds = new Set(state.expandedIds);
    newExpandedIds.add(anchorNodeId);

    const childIds = new Set(freshNodes.map((n) => n.id));
    const newExpansionMap = { ...state.expansionMap, [anchorNodeId]: childIds };

    const updatedNodes = state.rfNodes.map((n) =>
      n.id === anchorNodeId ? { ...n, data: { ...n.data, _expanded: true } } : n
    );

    set({
      rfNodes: [...updatedNodes, ...laidOut],
      rfEdges: [...state.rfEdges, ...builtEdges],
      expandedIds: newExpandedIds,
      expansionMap: newExpansionMap,
      activeNodeId: anchorNodeId,
      meta,
    });
  },

  collapseNode: (nodeId) => {
    const state = get();
    const childIds = state.expansionMap[nodeId];
    if (!childIds || childIds.size === 0) return;

    const toRemove = new Set();
    const queue = [...childIds];
    while (queue.length > 0) {
      const cid = queue.pop();
      if (toRemove.has(cid)) continue;
      toRemove.add(cid);
      const grandchildren = state.expansionMap[cid];
      if (grandchildren) {
        for (const gc of grandchildren) queue.push(gc);
      }
    }

    const newRfNodes = state.rfNodes
      .filter((n) => !toRemove.has(n.id))
      .map((n) => n.id === nodeId ? { ...n, data: { ...n.data, _expanded: false } } : n);
    const newRfEdges = state.rfEdges.filter(
      (e) => !toRemove.has(e.source) && !toRemove.has(e.target)
    );

    const newExpandedIds = new Set(state.expandedIds);
    newExpandedIds.delete(nodeId);
    for (const rid of toRemove) newExpandedIds.delete(rid);

    const newExpansionMap = { ...state.expansionMap };
    delete newExpansionMap[nodeId];
    for (const rid of toRemove) delete newExpansionMap[rid];

    set({
      rfNodes: newRfNodes,
      rfEdges: newRfEdges,
      expandedIds: newExpandedIds,
      expansionMap: newExpansionMap,
      activeNodeId: nodeId,
    });
  },

  resetView: () => {
    const state = get();
    set({
      rfNodes: state.baseNodes,
      rfEdges: state.baseEdges,
      expandedIds: new Set(),
      expansionMap: {},
      activeNodeId: null,
      meta: null,
    });
  },

  clearGraph: () =>
    set({
      rfNodes: [],
      rfEdges: [],
      baseNodes: [],
      baseEdges: [],
      baseApiNodes: [],
      baseApiEdges: [],
      expandedIds: new Set(),
      expansionMap: {},
      activeNodeId: null,
      meta: null,
      lastQuery: '',
      lastQueryId: null,
      error: null,
    }),

  onNodesChange: (changes) => {
    set((state) => {
      const updated = [...state.rfNodes];
      for (const change of changes) {
        if (change.type === 'position' && change.position) {
          const idx = updated.findIndex((n) => n.id === change.id);
          if (idx !== -1) updated[idx] = { ...updated[idx], position: change.position };
        }
      }
      return { rfNodes: updated };
    });
  },

  onEdgesChange: () => {},
}));
