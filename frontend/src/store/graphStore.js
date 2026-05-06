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

function radialLayout(apiNodes, existingPositions = {}, centerX = 0, centerY = 0) {
  const positioned = [];
  const count = apiNodes.length;

  if (count === 0) return positioned;

  if (count === 1) {
    const node = apiNodes[0];
    positioned.push(makeRfNode(node, existingPositions[node.id] || { x: centerX, y: centerY }));
    return positioned;
  }

  const rings = [];
  let placed = 0;
  let ring = 0;
  while (placed < count) {
    const radius = ring === 0 ? 0 : 180 * ring;
    const capacity = ring === 0 ? 1 : Math.min(Math.floor(2 * Math.PI * radius / 120), count - placed);
    rings.push({ radius, capacity });
    placed += capacity;
    ring++;
  }

  let idx = 0;
  for (const { radius, capacity } of rings) {
    for (let i = 0; i < capacity && idx < count; i++, idx++) {
      const node = apiNodes[idx];
      const existing = existingPositions[node.id];
      if (existing) {
        positioned.push(makeRfNode(node, existing));
        continue;
      }
      const angle = (2 * Math.PI * i) / capacity - Math.PI / 2;
      const x = centerX + radius * Math.cos(angle);
      const y = centerY + radius * Math.sin(angle);
      positioned.push(makeRfNode(node, { x, y }));
    }
  }

  return positioned;
}

function makeRfNode(node, position) {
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
    },
  };
}

function buildEdges(apiEdges) {
  const seen = new Set();
  return apiEdges
    .filter((e) => {
      const key = e.id || `${e.source}-${e.target}-${e.type}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .map((e) => ({
      id: e.id || `${e.source}-${e.target}-${e.type}`,
      source: e.source,
      target: e.target,
      type: 'default',
      animated: false,
      label: e.type?.replace(/_/g, ' ') || '',
      style: { stroke: '#475569', strokeWidth: 1.5 },
      labelStyle: { fontSize: 9, fill: '#94a3b8', fontWeight: 500 },
      labelBgStyle: { fill: '#0f172a', fillOpacity: 0.85 },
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
    const existingPositions = {};
    get().rfNodes.forEach((n) => {
      existingPositions[n.id] = n.position;
    });

    const rfNodes = radialLayout(apiNodes, existingPositions);
    const rfEdges = buildEdges(apiEdges);

    set((state) => ({
      rfNodes,
      rfEdges,
      baseNodes: rfNodes,
      baseEdges: rfEdges,
      baseApiNodes: apiNodes,
      baseApiEdges: apiEdges,
      expandedIds: new Set(),
      meta,
      lastQuery: query,
      lastQueryId: queryId,
      error: meta?.error || null,
      queryHistory: [
        { query, queryId, timestamp: Date.now(), nodeCount: apiNodes.length, edgeCount: apiEdges.length },
        ...state.queryHistory.slice(0, 19),
      ],
    }));
  },

  expandWithResult: (newApiNodes, newApiEdges, meta, anchorNodeId) => {
    const state = get();
    const existingNodeIds = new Set(state.rfNodes.map((n) => n.id));
    const existingEdgeIds = new Set(state.rfEdges.map((e) => e.id));

    const freshNodes = newApiNodes.filter((n) => !existingNodeIds.has(n.id));
    const freshEdges = newApiEdges.filter(
      (e) => !existingEdgeIds.has(e.id || `${e.source}-${e.target}-${e.type}`)
    );

    const existingPositions = {};
    state.rfNodes.forEach((n) => {
      existingPositions[n.id] = n.position;
    });

    const anchor = state.rfNodes.find((n) => n.id === anchorNodeId);
    const cx = anchor?.position?.x ?? 0;
    const cy = anchor?.position?.y ?? 0;

    const laidOut = radialLayout(freshNodes, existingPositions, cx, cy);
    const builtEdges = buildEdges(freshEdges);

    const newExpandedIds = new Set(state.expandedIds);
    freshNodes.forEach((n) => newExpandedIds.add(n.id));

    set({
      rfNodes: [...state.rfNodes, ...laidOut],
      rfEdges: [...state.rfEdges, ...builtEdges],
      expandedIds: newExpandedIds,
      meta,
    });
  },

  resetView: () => {
    const state = get();
    set({
      rfNodes: state.baseNodes,
      rfEdges: state.baseEdges,
      expandedIds: new Set(),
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
