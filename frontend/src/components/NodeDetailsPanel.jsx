import React, { useMemo, useState } from 'react';
import { useReactFlow } from '@xyflow/react';
import { useGraphStore } from '../store/graphStore';
import { postQuery } from '../api/client';

function formatValue(value) {
  if (value === null || value === undefined || value === '') return null;
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  if (typeof value === 'number') return Number.isInteger(value) ? value : value.toFixed(4);
  if (Array.isArray(value)) return value.length ? value.join(', ') : null;
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function getQuantile(values, q) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] === undefined) return sorted[base];
  return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
}

function getInterestLevel(weight, weights) {
  if (weight === null || weight === undefined || !weights.length) return 'N/A';
  const lowCut = getQuantile(weights, 0.33);
  const highCut = getQuantile(weights, 0.67);
  if (highCut !== null && weight >= highCut) return 'High';
  if (lowCut !== null && weight >= lowCut) return 'Medium';
  return 'Low';
}

function MetricRow({ label, value }) {
  const display = formatValue(value);
  if (display === null || display === undefined) return null;
  return (
    <div className="metric-row">
      <span className="metric-label">{label}</span>
      <span className="metric-value">{display}</span>
    </div>
  );
}

function getTopContacts(data) {
  if (Array.isArray(data?.top_contact_emails) && data.top_contact_emails.length) {
    return data.top_contact_emails.slice(0, 5);
  }
  if (Array.isArray(data?.top_contacts) && data.top_contacts.length) {
    return data.top_contacts.slice(0, 5).map((c) => c.email).filter(Boolean);
  }
  return [];
}

function truncate(value, maxLen) {
  if (!value) return '';
  const str = String(value);
  if (str.length <= maxLen) return str;
  return `${str.slice(0, maxLen - 1)}\u2026`;
}

function formatDate(ts) {
  if (!ts) return '';
  const dt = new Date(ts);
  if (Number.isNaN(dt.getTime())) return '';
  return dt.toISOString().slice(0, 10);
}

function shortName(value) {
  if (!value) return 'Unknown';
  const raw = String(value).replace(/<|>|"/g, '').trim();
  if (!raw) return 'Unknown';
  const parts = raw.split(/\s+/).filter(Boolean);
  const token = parts[0];
  if (token.includes('@')) return token.split('@')[0];
  return token;
}

function extractTopEmails(anchorId, nodes, edges, types) {
  const emailById = new Map(
    nodes.filter((n) => n.type === 'Email').map((n) => [n.id, n])
  );

  const connected = edges.filter((e) => types.includes(e.type));
  const candidates = connected
    .map((e) => {
      const emailId = e.source === anchorId ? e.target : e.source;
      return { edge: e, emailId };
    })
    .filter((item) => emailById.has(item.emailId));

  const sorted = [...candidates].sort((a, b) => {
    const ta = a.edge.timestamp ? new Date(a.edge.timestamp).getTime() : 0;
    const tb = b.edge.timestamp ? new Date(b.edge.timestamp).getTime() : 0;
    if (tb !== ta) return tb - ta;
    const wa = a.edge.weight ?? a.edge.interaction_count ?? 0;
    const wb = b.edge.weight ?? b.edge.interaction_count ?? 0;
    return wb - wa;
  });

  const picked = [];
  const seen = new Set();
  for (const item of sorted) {
    if (seen.has(item.emailId)) continue;
    seen.add(item.emailId);
    picked.push(item);
    if (picked.length >= 5) break;
  }

  const emailNodes = picked.map((p) => emailById.get(p.emailId)).filter(Boolean);
  const emailEdges = picked.map((p) => p.edge);

  return { emailNodes, emailEdges };
}

function summarizeParentNode(node, rfNodes, rfEdges) {
  const connectedIds = new Set();
  rfEdges.forEach((edge) => {
    if (edge.source === node.id) connectedIds.add(edge.target);
    if (edge.target === node.id) connectedIds.add(edge.source);
  });

  const connectedPeople = rfNodes.filter((n) =>
    n.data?.nodeType === 'Person' && connectedIds.has(n.id)
  );

  const domains = connectedPeople.map((n) => n.data?.domain).filter(Boolean);
  const domainCounts = domains.reduce((acc, d) => {
    acc[d] = (acc[d] || 0) + 1;
    return acc;
  }, {});
  const domain = Object.entries(domainCounts).sort((a, b) => b[1] - a[1])[0]?.[0]
    || node.data?.domain
    || 'N/A';

  const totalInterestWeight = connectedPeople.reduce((sum, p) => sum + (p.data?.topic_interest_weight || 0), 0);

  let topParticipant = null;
  connectedPeople.forEach((p) => {
    const weight = p.data?.topic_interest_weight;
    if (!topParticipant || (weight || 0) > (topParticipant.weight || 0)) {
      topParticipant = {
        name: p.data?.name || p.data?.email || p.id,
        weight: weight || 0,
        degree: p.data?.degree || 0,
      };
    }
  });

  if (!topParticipant && connectedPeople.length) {
    const byDegree = [...connectedPeople].sort((a, b) => (b.data?.degree || 0) - (a.data?.degree || 0))[0];
    topParticipant = { name: byDegree.data?.name || byDegree.data?.email || byDegree.id };
  }

  const peakMonths = connectedPeople.map((p) => p.data?.peak_month).filter(Boolean);
  const peakCounts = peakMonths.reduce((acc, m) => {
    acc[m] = (acc[m] || 0) + 1;
    return acc;
  }, {});
  const peakMonth = Object.entries(peakCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || 'N/A';

  return {
    topic: node.data?.topic_label || node.data?.label || node.data?.topic_phrase || 'N/A',
    domain,
    totalMatchingPeople: connectedPeople.length,
    topParticipant: topParticipant?.name || 'N/A',
    totalInterestWeight: connectedPeople.length ? totalInterestWeight : 'N/A',
    peakMonth,
  };
}

export default function NodeDetailsPanel() {
  const {
    rfNodes,
    rfEdges,
    activeNodeId,
    setActiveNode,
    openEmailSubgraph,
    closeEmailSubgraph,
    emailSubgraph,
    setError,
  } = useGraphStore();
  const { fitView } = useReactFlow();
  const [isLoadingEmails, setIsLoadingEmails] = useState(false);
  const selectedNode = rfNodes.find((node) => node.id === activeNodeId);
  const [showEmailBody, setShowEmailBody] = useState(false);

  const personWeights = useMemo(() => (
    rfNodes
      .filter((n) => n.data?.nodeType === 'Person')
      .map((n) => n.data?.topic_interest_weight)
      .filter((w) => typeof w === 'number')
  ), [rfNodes]);

  if (!selectedNode) return null;

  const data = selectedNode.data || {};
  const isPerson = data.nodeType === 'Person';
  const isEmail = data.nodeType === 'Email';

  const topContacts = isPerson ? getTopContacts(data) : [];

  const sharedThreads = isPerson ? data.topic_threads : null;

  const parentSummary = !isPerson && !isEmail
    ? summarizeParentNode(selectedNode, rfNodes, rfEdges)
    : null;

  const handleEmailAction = async (mode) => {
    if (!isPerson || !data.email || isLoadingEmails) return;
    const isSame = emailSubgraph.active && emailSubgraph.anchorId === selectedNode.id && emailSubgraph.mode === mode;
    if (isSame) {
      closeEmailSubgraph();
      return;
    }

    setIsLoadingEmails(true);
    try {
      const sentQuery = `EXPAND "${data.email}" DEPTH 1 EDGE_TYPE SENT LIMIT 50`;
      const receivedQuery = `RECEIVED_EMAILS "${data.email}" LIMIT 50`;

      let nodes = [];
      let edges = [];

      if (mode === 'sent') {
        const sentResult = await postQuery(sentQuery);
        nodes = sentResult.nodes || [];
        edges = sentResult.edges || [];
      } else {
        const receivedResult = await postQuery(receivedQuery);
        nodes = receivedResult.nodes || [];
        edges = receivedResult.edges || [];
      }

      const types = mode === 'sent' ? ['SENT'] : ['TO', 'CC'];
      const { emailNodes, emailEdges } = extractTopEmails(selectedNode.id, nodes, edges, types);

      const hydratedEmails = emailNodes.map((node) => {
        const date = formatDate(node.timestamp || node.sent_at || node.date);
        const sender = shortName(node.sender);
        return {
          ...node,
          label: truncate(node.subject || node.label || node.id, 20),
          sublabel: date ? `${sender} \u00b7 ${date}` : sender,
        };
      });

      const anchorNode = {
        ...data,
        id: selectedNode.id,
        type: data.nodeType || data.type || 'Person',
      };

      openEmailSubgraph(anchorNode, hydratedEmails, emailEdges, mode);
      setTimeout(() => {
        const state = useGraphStore.getState();
        const focusIds = new Set([anchorNode.id, ...hydratedEmails.map((n) => n.id)]);
        const nodes = state.rfNodes.filter((n) => focusIds.has(n.id));
        fitView({ padding: 0.2, duration: 300, nodes });
      }, 60);
    } catch (err) {
      setError(err.message || String(err));
    }
    setIsLoadingEmails(false);
  };

  return (
    <div className="node-details-panel">
      <div className="panel-header">
        <h2>Details</h2>
        <button
          className="panel-close"
          type="button"
          onClick={() => setActiveNode(null)}
          aria-label="Close details"
        >
          X
        </button>
      </div>

      <div className="metrics-body">
        {isPerson ? (
          <div className="metrics-section detail-section">
            <h4>Person</h4>
            <MetricRow label="Name" value={data.name} />
            <MetricRow label="Email" value={data.email} />
            <MetricRow label="Domain" value={data.domain} />
            <MetricRow label="Topic-interest weight" value={data.topic_interest_weight} />
            <MetricRow label="Sent count" value={data.sent_count} />
            <MetricRow label="Received count" value={data.received_count} />
            <MetricRow label="Peak month" value={data.peak_month} />
            <MetricRow label="Top contacts" value={topContacts} />
            <MetricRow label="Shared threads" value={sharedThreads} />
            <div className="details-actions">
              <button
                type="button"
                className={`details-action-btn ${emailSubgraph.active && emailSubgraph.mode === 'sent' && emailSubgraph.anchorId === selectedNode.id ? 'active' : ''}`}
                onClick={() => handleEmailAction('sent')}
                disabled={isLoadingEmails}
              >
                Sent
              </button>
              <button
                type="button"
                className={`details-action-btn ${emailSubgraph.active && emailSubgraph.mode === 'received' && emailSubgraph.anchorId === selectedNode.id ? 'active' : ''}`}
                onClick={() => handleEmailAction('received')}
                disabled={isLoadingEmails}
              >
                Received
              </button>
            </div>
          </div>
        ) : isEmail ? (
          <div className="metrics-section detail-section">
            <h4>Email</h4>
            <MetricRow label="Email ID" value={data.id} />
            <MetricRow label="Subject" value={data.subject} />
            <MetricRow label="Sender" value={data.sender} />
            <MetricRow label="Timestamp" value={data.timestamp} />
            <div className="details-actions">
              <button
                type="button"
                className="details-action-btn"
                onClick={() => setShowEmailBody((prev) => !prev)}
              >
                {showEmailBody ? 'Hide Body' : 'Show Body'}
              </button>
            </div>
            {showEmailBody && (
              <div className="detail-body">
                {data.body || data.body_snippet || 'No body available.'}
              </div>
            )}
          </div>
        ) : (
          <div className="metrics-section detail-section">
            <h4>Topic-Domain Summary</h4>
            <MetricRow label="Topic" value={parentSummary.topic} />
            <MetricRow label="Domain" value={parentSummary.domain} />
            <MetricRow label="Total matching people" value={parentSummary.totalMatchingPeople} />
            <MetricRow label="Top participant" value={parentSummary.topParticipant} />
            <MetricRow label="Total interest weight" value={parentSummary.totalInterestWeight} />
            <MetricRow label="Peak month" value={parentSummary.peakMonth} />
          </div>
        )}
      </div>
    </div>
  );
}
