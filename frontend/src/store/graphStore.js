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

const PATH_ROLE_COLORS = {
  Source: '#16a34a',
  Target: '#dc2626',
  Intermediate: '#2563eb',
};

const V_GAP = 160;
const H_GAP = 170;
const EXPANSION_PAGE_SIZE = 10;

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
  if (t === 'Person') return '';
  if (t === 'Email') return node.sender || '';
  if (t === 'Topic') return `${node.email_count ?? '?'} emails`;
  if (t === 'Thread') return node.dominant_topic || '';
  if (t === 'Keyword') return `${node.email_count ?? '?'} emails`;
  return '';
}

function makeRfNode(node, position, extra = {}) {
  const roleColor = extra.pathRole ? PATH_ROLE_COLORS[extra.pathRole] : null;
  const driftColor = extra.driftColor || node.drift_color || null;
  const driftStage = extra.driftStage || node.drift_stage || null;
  return {
    id: node.id,
    type: 'graphNode',
    position,
    data: {
      ...node,
      label: getNodeLabel(node),
      sublabel: getNodeSublabel(node),
      nodeType: node.type,
      color: roleColor || driftColor || NODE_COLORS[node.type] || NODE_COLORS.default,
      sizeWeight: node.topic_interest_weight || node.total_interest_weight || 0,
      driftStage,
      ...extra,
    },
  };
}

function driftLayout(allNodes, apiEdges, meta, centerX = 0, startY = 0) {
  if (!meta?.drift_threads?.length) {
    return treeLayout(allNodes, apiEdges, centerX, startY);
  }

  const nodeMap = new Map(allNodes.map((n) => [n.id, n]));
  const positioned = [];

  meta.drift_threads.forEach((thread, rowIndex) => {
    const ids = thread.email_ids || [];
    if (!ids.length) return;
    const totalW = (ids.length - 1) * H_GAP;
    const sx = centerX - totalW / 2;
    const y = startY + rowIndex * V_GAP;

    ids.forEach((nid, i) => {
      const node = nodeMap.get(nid);
      if (node) positioned.push(makeRfNode(node, { x: sx + i * H_GAP, y }));
    });
  });

  return positioned;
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

function pathLayout(allNodes, apiEdges, pathMeta, centerX = 0, startY = 0) {
  const nodeMap = new Map(allNodes.map((n) => [n.id, n]));
  const orderedIds = pathMeta?.exists
    ? pathMeta.node_ids
    : [pathMeta?.source_id, pathMeta?.target_id].filter(Boolean);

  if (orderedIds.length === 0) {
    return treeLayout(allNodes, apiEdges, centerX, startY);
  }

  const positioned = [];
  const stepById = new Map((pathMeta?.steps || []).map((s) => [s.node_id, s]));
  const totalH = (orderedIds.length - 1) * V_GAP;
  const topY = startY - totalH / 2;

  orderedIds.forEach((nid, i) => {
    const node = nodeMap.get(nid);
    if (!node) return;
    const step = stepById.get(nid);
    let pathRole = step?.role;
    if (!pathRole && i === 0) pathRole = 'Source';
    if (!pathRole && i === orderedIds.length - 1) pathRole = 'Target';
    positioned.push(makeRfNode(node, { x: centerX, y: topY + i * V_GAP }, {
      pathRole,
      pathIndex: i,
      bridgeStrength: step?.bridge_strength,
      balanceRatio: step?.balance_ratio,
    }));
  });

  const used = new Set(orderedIds);
  const orphans = allNodes.filter((n) => !used.has(n.id));
  const totalW = (orphans.length - 1) * H_GAP;
  const sx = centerX - totalW / 2;
  orphans.forEach((node, i) => {
    positioned.push(makeRfNode(node, { x: sx + i * H_GAP, y: topY + totalH + V_GAP }));
  });

  return positioned;
}

function rankedVerticalLayout(allNodes, centerX = 0, startY = 0) {
  const sorted = [...allNodes].sort((a, b) => (b.sent_count || 0) - (a.sent_count || 0));
  return sorted.map((node, i) => (
    makeRfNode(node, { x: centerX, y: startY + i * V_GAP }, {
      sizeWeight: node.sent_count || 0,
    })
  ));
}

function similarToLayout(allNodes, meta, centerX = 0, startY = 0) {
  const seedId = meta?.similar_to?.seed_id;
  if (!seedId) return treeLayout(allNodes, [], centerX, startY);

  const nodeMap = new Map(allNodes.map((n) => [n.id, n]));
  const ordered = [seedId, ...(meta?.similar_to?.ranking || [])].filter((id) => nodeMap.has(id));

  return ordered.map((nid, i) => {
    const node = nodeMap.get(nid);
    return makeRfNode(node, { x: centerX, y: startY + i * V_GAP });
  });
}

function buildEdges(apiEdges, knownNodeIds, pathMeta = null) {
  const seen = new Set();
  const pathEdgeIds = new Set(pathMeta?.edge_ids || []);
  const pathEdgeEndpoints = new Map((pathMeta?.edge_ids || []).map((edgeId, i) => [
    edgeId,
    {
      source: pathMeta?.node_ids?.[i],
      target: pathMeta?.node_ids?.[i + 1],
    },
  ]));
  const weights = apiEdges
    .map((e) => e.weight || 0)
    .filter((w) => typeof w === 'number' && w > 0);
  const maxWeight = Math.max(...weights, 1);

  return apiEdges
    .filter((e) => {
      if (knownNodeIds && (!knownNodeIds.has(e.source) || !knownNodeIds.has(e.target))) return false;
      const key = e.id || `${e.source}-${e.target}-${e.type}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .map((e) => {
      const pathEndpoints = pathEdgeEndpoints.get(e.id);
      const source = pathEndpoints?.source || e.source;
      const target = pathEndpoints?.target || e.target;
      const edgeLabel = (e.type === 'COMMUNICATES_WITH' || e.type === 'WORKS_WITH'
        || e.type === 'MATCHES_INTERSECTION' || e.type === 'SIMILAR_TO'
        || e.type === 'MUTUAL_CONTACT')
        ? ''
        : (e.weight ? `${e.type?.replace(/_/g, ' ') || 'EDGE'} ${e.weight}` : (e.type?.replace(/_/g, ' ') || ''));
      return {
        id: e.id || `${e.source}-${e.target}-${e.type}`,
        source,
        target,
        type: 'smoothstep',
        animated: false,
        label: edgeLabel,
        style: {
          stroke: e.type === 'MATCHES_INTERSECTION'
            ? '#0f766e'
            : (pathEdgeIds.has(e.id) ? '#334155' : '#b0b8c8'),
          strokeWidth: e.weight ? Math.max(2, Math.min(8, 1.5 + (e.weight / maxWeight) * 5)) : 1.5,
          opacity: e.type === 'COMMUNICATES_WITH' || e.type === 'WORKS_WITH' ? 0.38 : 0.95,
        },
        labelStyle: { fontSize: 9, fill: '#475569', fontWeight: 600 },
        labelBgStyle: { fill: '#ffffff', fillOpacity: 0.92 },
        labelBgPadding: [4, 2],
        data: { ...e, isPathEdge: pathEdgeIds.has(e.id) },
      };
    });
}

function pickHubNode(nodes, edges) {
  if (!nodes.length) return null;
  const degree = new Map(nodes.map((n) => [n.id, 0]));
  edges.forEach((e) => {
    if (degree.has(e.source)) degree.set(e.source, degree.get(e.source) + 1);
    if (degree.has(e.target)) degree.set(e.target, degree.get(e.target) + 1);
  });
  let best = nodes[0];
  let maxDeg = degree.get(best.id) || 0;
  for (const node of nodes) {
    const d = degree.get(node.id) || 0;
    if (d > maxDeg) {
      maxDeg = d;
      best = node;
    }
  }
  return best;
}

function pickMutualRoots(nodes, meta) {
  const seeds = meta?.mutual_contacts?.seed_ids || [];
  return seeds.map((id) => nodes.find((n) => n.id === id)).filter(Boolean);
}

function collectSubtree(expansionMap, parentId) {
  const childIds = expansionMap[parentId];
  if (!childIds || childIds.size === 0) return new Set();
  const toRemove = new Set();
  const queue = [...childIds];
  while (queue.length > 0) {
    const cid = queue.pop();
    if (toRemove.has(cid)) continue;
    toRemove.add(cid);
    const grandchildren = expansionMap[cid];
    if (grandchildren) {
      for (const gc of grandchildren) queue.push(gc);
    }
  }
  return toRemove;
}

function buildPagedExpansion(state, parentId, page) {
  const entry = state.expansionPages[parentId];
  if (!entry) return state;

  const total = entry.allNodes.length;
  const pageSize = entry.pageSize || EXPANSION_PAGE_SIZE;
  const pageCount = Math.max(1, Math.ceil(total / pageSize));
  const currentPage = Math.max(0, Math.min(page, pageCount - 1));
  const visibleCount = Math.min(total, (currentPage + 1) * pageSize);
  const pageNodes = entry.allNodes.slice(0, visibleCount);
    const remaining = Math.max(0, total - (start + pageNodes.length)); // Keep remaining calculation
    const showPager = false; // Disable pager

  const anchor = state.rfNodes.find((n) => n.id === parentId);
  const cx = anchor?.position?.x ?? 0;
  const cy = (anchor?.position?.y ?? 0) + V_GAP;

    const count = pageNodes.length; // Adjust count without pager
  const totalW = (count - 1) * H_GAP;
  const sx = cx - totalW / 2;

  const toRemove = collectSubtree(state.expansionMap, parentId);
  const newRfNodes = state.rfNodes
    .filter((n) => !toRemove.has(n.id))
    .map((n) => n.id === parentId ? { ...n, data: { ...n.data, _expanded: true } } : n);
  const newRfEdges = state.rfEdges.filter(
    (e) => !toRemove.has(e.source) && !toRemove.has(e.target)
  );

  const laidOut = pageNodes.map((node, i) => (
    makeRfNode(node, { x: sx + i * H_GAP, y: cy }, {
      _fadeIndex: i,
      _pageParent: parentId,
    })
  ));

  const allKnownIds = new Set([parentId, ...pageNodes.map((n) => n.id)]);
  const builtEdges = buildEdges(entry.allEdges, allKnownIds);


  const newExpandedIds = new Set(state.expandedIds);
  newExpandedIds.add(parentId);
  for (const rid of toRemove) newExpandedIds.delete(rid);

  const newExpansionMap = { ...state.expansionMap };
  delete newExpansionMap[parentId];
  for (const rid of toRemove) delete newExpansionMap[rid];
  newExpansionMap[parentId] = new Set(pageNodes.map((n) => n.id));

  const nextEntry = {
    ...entry,
    page: currentPage,
    pageSize,
    total,
    currentChildIds: new Set(pageNodes.map((n) => n.id)),
  };

  return {
    ...state,
      rfNodes: [...newRfNodes, ...laidOut], // Remove pager node
      rfEdges: [...newRfEdges, ...builtEdges], // Remove pager edge
    expandedIds: newExpandedIds,
    expansionMap: newExpansionMap,
    expansionPages: { ...state.expansionPages, [parentId]: nextEntry },
    activeNodeId: parentId,
    activeEdgeId: null,
  };
}

function buildIntersectionPage(state, parentId, page) {
  const entry = state.expansionPages[parentId];
  if (!entry) return state;

  const total = entry.allNodes.length;
  const pageSize = entry.pageSize || 10;
  const pageCount = Math.max(1, Math.ceil(total / pageSize));
  const currentPage = Math.max(0, Math.min(page, pageCount - 1));
  const visibleCount = Math.min(total, (currentPage + 1) * pageSize);
  const pageNodes = entry.allNodes.slice(0, visibleCount);

  const parent = state.baseApiNodes.find((n) => n.id === parentId) || state.baseNodes.find((n) => n.id === parentId)?.data;
  if (!parent) return state;

  const allNodes = [parent, ...pageNodes];
  const nodeIds = new Set(allNodes.map((n) => n.id));
  const filteredEdges = entry.allEdges.filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target));

  const rfNodes = treeLayout(allNodes, filteredEdges, 0, 0);
  const rfEdges = buildEdges(filteredEdges, nodeIds);

  const hasPrev = visibleCount > pageSize;
  const hasNext = visibleCount < total;
  if (hasPrev || hasNext) {
    const parentRf = rfNodes.find((n) => n.id === parentId);
    const cx = parentRf?.position?.x ?? 0;
    const childYs = rfNodes.filter((n) => n.id !== parentId).map((n) => n.position?.y ?? 0);
    const maxChildY = childYs.length ? Math.max(...childYs) : (parentRf?.position?.y ?? 0) + V_GAP;
    const cy = maxChildY + V_GAP * 0.85;
    const totalW = ((hasPrev ? 1 : 0) + (hasNext ? 1 : 0) - 1) * H_GAP;
    let sx = cx - totalW / 2;

    if (hasPrev) {
      const prevId = `pager_prev_${parentId}_${currentPage}`;
      rfNodes.push({
        id: prevId,
        type: 'pagerNode',
        position: { x: sx, y: cy },
        data: { symbol: '-', label: 'Previous', pagerDir: 'prev', parentId, page: currentPage - 1 },
      });
      rfEdges.push({
        id: `pager_edge_prev_${parentId}_${currentPage}`,
        source: parentId,
        target: prevId,
        type: 'smoothstep',
        animated: false,
        style: { stroke: '#6366F1', strokeWidth: 1.5, strokeDasharray: '4 3', opacity: 0.4 },
        data: { isPagerEdge: true },
      });
      sx += H_GAP;
    }

    if (hasNext) {
      const nextId = `pager_next_${parentId}_${currentPage}`;
      rfNodes.push({
        id: nextId,
        type: 'pagerNode',
        position: { x: sx, y: cy },
        data: { symbol: '+', label: 'Next', pagerDir: 'next', parentId, page: currentPage + 1 },
      });
      rfEdges.push({
        id: `pager_edge_next_${parentId}_${currentPage}`,
        source: parentId,
        target: nextId,
        type: 'smoothstep',
        animated: false,
        style: { stroke: '#6366F1', strokeWidth: 1.5, strokeDasharray: '4 3', opacity: 0.4 },
        data: { isPagerEdge: true },
      });
    }
  }

  const nextEntry = {
    ...entry,
    page: currentPage,
    currentChildIds: new Set(pageNodes.map((n) => n.id)),
  };

  return {
    ...state,
    rfNodes,
    rfEdges,
    expandedIds: new Set(),
    expansionMap: { [parentId]: new Set(pageNodes.map((n) => n.id)) },
    expansionPages: { ...state.expansionPages, [parentId]: nextEntry },
    activeNodeId: parentId,
    activeEdgeId: null,
  };
}

function buildMutualContactsPage(state, parentId, page) {
  const entry = state.expansionPages[parentId];
  if (!entry) return state;

  const parentIds = entry.parentIds || [parentId];
  const parents = parentIds
    .map((pid) => state.baseApiNodes.find((n) => n.id === pid) || state.baseNodes.find((n) => n.id === pid)?.data)
    .filter(Boolean);
  if (!parents.length) return state;

  const total = entry.allNodes.length;
  const pageSize = entry.pageSize || 4;
  const pageCount = Math.max(1, Math.ceil(total / pageSize));
  const currentPage = Math.max(0, Math.min(page, pageCount - 1));
  const visibleCount = Math.min(total, (currentPage + 1) * pageSize);
  const pageNodes = entry.allNodes.slice(0, visibleCount);

  const allNodes = [...parents, ...pageNodes];
  const nodeIds = new Set(allNodes.map((n) => n.id));
  const filteredEdges = entry.allEdges.filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target));

  const rfNodes = [];
  const parentW = (parents.length - 1) * H_GAP;
  const parentStart = -parentW / 2;
  parents.forEach((node, i) => {
    rfNodes.push(makeRfNode(node, { x: parentStart + i * H_GAP, y: 0 }));
  });

  const childW = (pageNodes.length - 1) * H_GAP;
  const childStart = -childW / 2;
  pageNodes.forEach((node, i) => {
    rfNodes.push(makeRfNode(node, { x: childStart + i * H_GAP, y: V_GAP }));
  });

  const rfEdges = buildEdges(filteredEdges, nodeIds);

  const hasPrev = visibleCount > pageSize;
  const hasNext = visibleCount < total;
  if (hasPrev || hasNext) {
    const cx = 0;
    const cy = V_GAP * 1.85;
    const totalW = ((hasPrev ? 1 : 0) + (hasNext ? 1 : 0) - 1) * H_GAP;
    let sx = cx - totalW / 2;

    if (hasPrev) {
      const prevId = `pager_prev_${parentId}_${currentPage}`;
      rfNodes.push({
        id: prevId,
        type: 'pagerNode',
        position: { x: sx, y: cy },
        data: { symbol: '-', label: 'Previous', pagerDir: 'prev', parentId, page: currentPage - 1 },
      });
      rfEdges.push({
        id: `pager_edge_prev_${parentId}_${currentPage}`,
        source: parents[0].id,
        target: prevId,
        type: 'smoothstep',
        animated: false,
        style: { stroke: '#6366F1', strokeWidth: 1.5, strokeDasharray: '4 3', opacity: 0.4 },
        data: { isPagerEdge: true },
      });
      sx += H_GAP;
    }

    if (hasNext) {
      const nextId = `pager_next_${parentId}_${currentPage}`;
      rfNodes.push({
        id: nextId,
        type: 'pagerNode',
        position: { x: sx, y: cy },
        data: { symbol: '+', label: 'Next', pagerDir: 'next', parentId, page: currentPage + 1 },
      });
      rfEdges.push({
        id: `pager_edge_next_${parentId}_${currentPage}`,
        source: parents[0].id,
        target: nextId,
        type: 'smoothstep',
        animated: false,
        style: { stroke: '#6366F1', strokeWidth: 1.5, strokeDasharray: '4 3', opacity: 0.4 },
        data: { isPagerEdge: true },
      });
    }
  }

  const nextEntry = {
    ...entry,
    page: currentPage,
    currentChildIds: new Set(pageNodes.map((n) => n.id)),
  };

  return {
    ...state,
    rfNodes,
    rfEdges,
    expandedIds: new Set(),
    expansionMap: { [parentId]: new Set(pageNodes.map((n) => n.id)) },
    expansionPages: { ...state.expansionPages, [parentId]: nextEntry },
    activeNodeId: parentId,
    activeEdgeId: null,
  };
}

function buildEmailSubgraphState(state, anchorNode, emailNodes, emailEdges, mode) {
  if (!anchorNode) return state;

  const anchor = {
    ...anchorNode,
    type: anchorNode.type || anchorNode.nodeType || 'Person',
  };

  const anchorRf = state.rfNodes.find((n) => n.id === anchor.id) || makeRfNode(anchor, { x: 0, y: 0 }, { _expanded: false });
  const cx = anchorRf.position?.x ?? 0;
  const cy = (anchorRf.position?.y ?? 0) + V_GAP;

  const totalW = (emailNodes.length - 1) * H_GAP;
  const sx = cx - totalW / 2;
  const y = cy;

  const laidOut = emailNodes.map((node, i) => {
    const emailNode = { ...node, type: node.type || node.nodeType || 'Email' };
    return makeRfNode(emailNode, { x: sx + i * H_GAP, y }, {
      _fadeIndex: i,
      _emailMode: mode,
    });
  });

  const knownIds = new Set([anchor.id, ...emailNodes.map((n) => n.id)]);
  const builtEdges = buildEdges(emailEdges, knownIds);

  const emailNodeIds = new Set(laidOut.map((n) => n.id));
  const emailEdgeIds = new Set(builtEdges.map((e) => e.id));

  const existingNodeIds = new Set(state.rfNodes.map((n) => n.id));
  const filteredNodes = state.rfNodes.filter((n) => !state.emailSubgraph.nodeIds?.has(n.id));
  const nextNodes = [
    ...filteredNodes,
    ...laidOut.filter((n) => !existingNodeIds.has(n.id)),
  ];

  const existingEdgeIds = new Set(state.rfEdges.map((e) => e.id));
  const filteredEdges = state.rfEdges.filter((e) => !state.emailSubgraph.edgeIds?.has(e.id));
  const nextEdges = [
    ...filteredEdges,
    ...builtEdges.filter((e) => !existingEdgeIds.has(e.id)),
  ];

  return {
    ...state,
    rfNodes: nextNodes,
    rfEdges: nextEdges,
    activeNodeId: anchor.id,
    activeEdgeId: null,
    emailSubgraph: {
      active: true,
      mode,
      anchorId: anchor.id,
      nodeIds: emailNodeIds,
      edgeIds: emailEdgeIds,
    },
  };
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
  expansionPages: {},
  emailSubgraph: {
    active: false,
    mode: null,
    anchorId: null,
    nodeIds: new Set(),
    edgeIds: new Set(),
  },
  activeNodeId: null,
  activeEdgeId: null,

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
  setActiveNode: (nodeId) => set({ activeNodeId: nodeId, activeEdgeId: null }),
  setActiveEdge: (edgeId) => set({ activeEdgeId: edgeId, activeNodeId: null }),
  setExpansionPage: (parentId, page) => set((state) => {
    const entry = state.expansionPages[parentId];
    if (entry?.layout === 'tree') {
      return buildIntersectionPage(state, parentId, page);
    }
    if (entry?.layout === 'mutual') {
      return buildMutualContactsPage(state, parentId, page);
    }
    return buildPagedExpansion(state, parentId, page);
  }),
  openEmailSubgraph: (anchorNode, emailNodes, emailEdges, mode) => set((state) => {
    const nextState = buildEmailSubgraphState(state, anchorNode, emailNodes, emailEdges, mode);
    return nextState;
  }),
  closeEmailSubgraph: () => set((state) => {
    if (!state.emailSubgraph.active) return state;
    const nodeIds = state.emailSubgraph.nodeIds || new Set();
    const edgeIds = state.emailSubgraph.edgeIds || new Set();
    return {
      ...state,
      rfNodes: state.rfNodes.filter((n) => !nodeIds.has(n.id)),
      rfEdges: state.rfEdges.filter((e) => !edgeIds.has(e.id)),
      emailSubgraph: {
        active: false,
        mode: null,
        anchorId: null,
        nodeIds: new Set(),
        edgeIds: new Set(),
      },
    };
  }),

  setQueryResult: (apiNodes, apiEdges, meta, query, queryId) => {
    const visibleApiNodes = apiNodes.filter((node) => node.type !== 'IntersectionFilter');
    const intersectionNodeIds = new Set(
      apiNodes
        .filter((node) => node.type === 'IntersectionFilter')
        .map((node) => node.id)
    );
    const visibleApiEdges = apiEdges.filter((edge) =>
      !intersectionNodeIds.has(edge.source) && !intersectionNodeIds.has(edge.target)
    );
    if (meta?.intersection?.parent_id) {
      const parentId = meta.intersection.parent_id;
      const parentNode = apiNodes.find((n) => n.id === parentId);
      const orderedIds = (meta.intersection.ranking || []).map((r) => r.id);
      const personNodes = visibleApiNodes
        .filter((n) => n.id !== parentId)
        .sort((a, b) => orderedIds.indexOf(a.id) - orderedIds.indexOf(b.id));

      set((state) => {
        const baseApiNodes = [parentNode, ...personNodes].filter(Boolean);
        const entry = {
          allNodes: personNodes,
          allEdges: apiEdges,
          page: 0,
          pageSize: 10,
          total: personNodes.length,
          currentChildIds: new Set(),
          layout: 'tree',
        };

        const draft = {
          ...state,
          baseApiNodes,
          baseApiEdges: apiEdges,
          expandedIds: new Set(),
          expansionMap: {},
          expansionPages: { [parentId]: entry },
          emailSubgraph: {
            active: false,
            mode: null,
            anchorId: null,
            nodeIds: new Set(),
            edgeIds: new Set(),
          },
          activeNodeId: parentId,
          activeEdgeId: null,
          meta,
          lastQuery: query,
          lastQueryId: queryId,
          error: meta?.error || null,
          queryHistory: [
            { query, queryId, timestamp: Date.now(), nodeCount: baseApiNodes.length, edgeCount: apiEdges.length },
            ...state.queryHistory.slice(0, 19),
          ],
        };

        const paged = buildIntersectionPage(draft, parentId, 0);
        return {
          ...paged,
          baseNodes: paged.rfNodes,
          baseEdges: paged.rfEdges,
        };
      });
      return;
    }

    let allNodes = fillMissingNodes(visibleApiNodes, visibleApiEdges);
    const allNodeIds = new Set(allNodes.map((n) => n.id));
    const skipPagedTypes = new Set(['TOP_COMMUNICATORS', 'SIMILAR_TO', 'LONGEST_THREADS', 'CONVERSATION_TREE', 'FIND_THREAD_TOPIC_DRIFT']);
    const hasLimit = /\bLIMIT\s+\d+/i.test(query || '');
    if (!hasLimit && !skipPagedTypes.has(meta?.query_type) && !meta?.path && !meta?.drift_layout && allNodes.length > 5) {
      if (meta?.query_type === 'MUTUAL_CONTACTS') {
        const roots = pickMutualRoots(allNodes, meta);
        if (roots.length) {
          const rootIds = new Set(roots.map((r) => r.id));
          const children = allNodes.filter((n) => !rootIds.has(n.id));
          const entry = {
            allNodes: children,
            allEdges: visibleApiEdges,
            page: 0,
            pageSize: 4,
            total: children.length,
            currentChildIds: new Set(),
            layout: 'mutual',
            parentIds: roots.map((r) => r.id),
          };

          set((state) => {
            const draft = {
              ...state,
              baseApiNodes: allNodes,
              baseApiEdges: visibleApiEdges,
              expandedIds: new Set(),
              expansionMap: {},
              expansionPages: { [roots[0].id]: entry },
              emailSubgraph: {
                active: false,
                mode: null,
                anchorId: null,
                nodeIds: new Set(),
                edgeIds: new Set(),
              },
              activeNodeId: roots[0].id,
              activeEdgeId: null,
              meta,
              lastQuery: query,
              lastQueryId: queryId,
              error: meta?.error || null,
              queryHistory: [
                { query, queryId, timestamp: Date.now(), nodeCount: allNodes.length, edgeCount: visibleApiEdges.length },
                ...state.queryHistory.slice(0, 19),
              ],
            };

            const paged = buildMutualContactsPage(draft, roots[0].id, 0);
            return {
              ...paged,
              baseNodes: paged.rfNodes,
              baseEdges: paged.rfEdges,
            };
          });
          return;
        }
      }

      const hub = pickHubNode(allNodes, visibleApiEdges);
      if (hub) {
        const children = allNodes.filter((n) => n.id !== hub.id);
        const entry = {
          allNodes: children,
          allEdges: visibleApiEdges,
          page: 0,
          pageSize: 4,
          total: children.length,
          currentChildIds: new Set(),
          layout: 'tree',
        };

        set((state) => {
          const draft = {
            ...state,
            baseApiNodes: allNodes,
            baseApiEdges: visibleApiEdges,
            expandedIds: new Set(),
            expansionMap: {},
            expansionPages: { [hub.id]: entry },
            emailSubgraph: {
              active: false,
              mode: null,
              anchorId: null,
              nodeIds: new Set(),
              edgeIds: new Set(),
            },
            activeNodeId: hub.id,
            activeEdgeId: null,
            meta,
            lastQuery: query,
            lastQueryId: queryId,
            error: meta?.error || null,
            queryHistory: [
              { query, queryId, timestamp: Date.now(), nodeCount: allNodes.length, edgeCount: visibleApiEdges.length },
              ...state.queryHistory.slice(0, 19),
            ],
          };

          const paged = buildIntersectionPage(draft, hub.id, 0);
          return {
            ...paged,
            baseNodes: paged.rfNodes,
            baseEdges: paged.rfEdges,
          };
        });
        return;
      }
    }
    if (meta?.query_type === 'TOP_COMMUNICATORS') {
      allNodes = allNodes.map((node) => (
        node.type === 'Person'
          ? { ...node, sizeWeight: node.sent_count || 0 }
          : node
      ));
    }
    const rfNodes = meta?.path
      ? pathLayout(allNodes, visibleApiEdges, meta.path)
      : (meta?.drift_layout === 'horizontal'
        ? driftLayout(allNodes, visibleApiEdges, meta)
        : (meta?.query_type === 'TOP_COMMUNICATORS'
          ? rankedVerticalLayout(allNodes)
          : (meta?.query_type === 'SIMILAR_TO'
            ? similarToLayout(allNodes, meta)
            : treeLayout(allNodes, visibleApiEdges))));
    const rfEdges = buildEdges(visibleApiEdges, allNodeIds, meta?.path);

    set((state) => ({
      rfNodes,
      rfEdges,
      baseNodes: rfNodes,
      baseEdges: rfEdges,
      baseApiNodes: allNodes,
      baseApiEdges: visibleApiEdges,
      expandedIds: new Set(),
      expansionMap: {},
      expansionPages: {},
      emailSubgraph: {
        active: false,
        mode: null,
        anchorId: null,
        nodeIds: new Set(),
        edgeIds: new Set(),
      },
      activeNodeId: null,
      activeEdgeId: null,
      meta,
      lastQuery: query,
      lastQueryId: queryId,
      error: meta?.error || null,
      queryHistory: [
        { query, queryId, timestamp: Date.now(), nodeCount: allNodes.length, edgeCount: visibleApiEdges.length },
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

    const nextPages = {
      ...state.expansionPages,
      [anchorNodeId]: {
        allNodes: freshNodes,
        allEdges: freshEdges,
        page: 0,
        pageSize: EXPANSION_PAGE_SIZE,
        total: freshNodes.length,
        currentChildIds: new Set(),
      },
    };

    set((prev) => ({
      ...buildPagedExpansion({ ...prev, expansionPages: nextPages }, anchorNodeId, 0),
      meta,
    }));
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

    const newExpansionPages = { ...state.expansionPages };
    delete newExpansionPages[nodeId];
    for (const rid of toRemove) delete newExpansionPages[rid];

    set({
      rfNodes: newRfNodes,
      rfEdges: newRfEdges,
      expandedIds: newExpandedIds,
      expansionMap: newExpansionMap,
      expansionPages: newExpansionPages,
      activeNodeId: nodeId,
      activeEdgeId: null,
    });
  },

  resetView: () => {
    const state = get();
    set({
      rfNodes: state.baseNodes,
      rfEdges: state.baseEdges,
      expandedIds: new Set(),
      expansionMap: {},
      expansionPages: {},
      emailSubgraph: {
        active: false,
        mode: null,
        anchorId: null,
        nodeIds: new Set(),
        edgeIds: new Set(),
      },
      activeNodeId: null,
      activeEdgeId: null,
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
      expansionPages: {},
      emailSubgraph: {
        active: false,
        mode: null,
        anchorId: null,
        nodeIds: new Set(),
        edgeIds: new Set(),
      },
      activeNodeId: null,
      activeEdgeId: null,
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
