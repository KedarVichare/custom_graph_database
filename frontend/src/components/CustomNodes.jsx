import React, { memo, useCallback } from 'react';
import { Handle, Position } from '@xyflow/react';
import { useGraphStore } from '../store/graphStore';

const TYPE_ICONS = {
  Person: '\u{1F464}',
  Email: '\u{2709}',
  Topic: '\u{1F3F7}',
  Thread: '\u{1F4AC}',
  Keyword: '\u{1F511}',
  Org: '\u{1F3E2}',
};

function BubbleNode({ id, data, selected }) {
  const { label, sublabel, nodeType, color, _expanded, pathRole } = data;
  const icon = TYPE_ICONS[nodeType] || '\u{25CF}';
  const collapseNode = useGraphStore((s) => s.collapseNode);
  const isActive = useGraphStore((s) => s.activeNodeId === id);

  const handleCollapse = useCallback((e) => {
    e.stopPropagation();
    collapseNode(id);
  }, [id, collapseNode]);

  const classes = ['bubble-node'];
  if (data.classification) classes.push(`interest-${String(data.classification).toLowerCase()}`);
  if (data.driftStage) classes.push(`drift-${String(data.driftStage).toLowerCase()}`);
  if (nodeType) classes.push(`node-${String(nodeType).toLowerCase()}`);
  if (selected) classes.push('selected');
  if (isActive) classes.push('active');
  if (data._fadeIndex !== undefined) classes.push('fade-in');
  const weight = Number(data.sizeWeight ?? data.topic_interest_weight ?? data.total_interest_weight ?? 0);
  const scale = weight > 0 ? Math.max(0.92, Math.min(1.35, 0.92 + Math.log10(weight + 1) * 0.18)) : 1;
  const animationDelay = data._fadeIndex !== undefined ? `${data._fadeIndex * 40}ms` : undefined;

  return (
    <div className={classes.join(' ')} style={{ '--node-color': color, '--node-scale': scale, animationDelay }}>
      <Handle type="target" position={Position.Top} className="bubble-handle" />
      <Handle type="target" position={Position.Left} className="bubble-handle" />
      <div className="bubble-circle">
        <span className="bubble-icon">{icon}</span>
        <span className="bubble-type">{pathRole || nodeType}</span>
      </div>
      <div className="bubble-label" title={label}>{label}</div>
      {sublabel && <div className="bubble-sublabel" title={sublabel}>{sublabel}</div>}
      {nodeType === 'Person' && (
        <div className="person-hover">
          <div className="person-hover-name">{data.name || data.email || data.id}</div>
          <div className="person-hover-email">{data.email || '—'}</div>
          <div className="person-hover-metrics">
            <div>
              <div className="person-hover-label">Sent</div>
              <div className="person-hover-value">{data.sent_count ?? '—'}</div>
            </div>
            <div>
              <div className="person-hover-label">Recv</div>
              <div className="person-hover-value">{data.received_count ?? '—'}</div>
            </div>
            <div>
              <div className="person-hover-label">Degree</div>
              <div className="person-hover-value">{data.degree ?? '—'}</div>
            </div>
          </div>
        </div>
      )}
      <Handle type="source" position={Position.Bottom} className="bubble-handle" />
      <Handle type="source" position={Position.Right} className="bubble-handle" />
    </div>
  );
}

export const BubbleNodeMemo = memo(BubbleNode);

function PagerNode({ data }) {
  return (
    <div className="pager-node">
      <Handle type="target" position={Position.Top} className="pager-handle" />
      <div className="pager-symbol">{data.symbol}</div>
      <div className="pager-label">{data.label}</div>
      <Handle type="source" position={Position.Bottom} className="pager-handle" />
    </div>
  );
}

export const nodeTypes = {
  graphNode: BubbleNodeMemo,
  pagerNode: PagerNode,
};
