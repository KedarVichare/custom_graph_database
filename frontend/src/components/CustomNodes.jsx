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
  const { label, sublabel, nodeType, color, _expanded } = data;
  const icon = TYPE_ICONS[nodeType] || '\u{25CF}';
  const collapseNode = useGraphStore((s) => s.collapseNode);
  const isActive = useGraphStore((s) => s.activeNodeId === id);

  const handleCollapse = useCallback((e) => {
    e.stopPropagation();
    collapseNode(id);
  }, [id, collapseNode]);

  const classes = ['bubble-node'];
  if (selected) classes.push('selected');
  if (isActive) classes.push('active');

  return (
    <div className={classes.join(' ')} style={{ '--node-color': color }}>
      <Handle type="target" position={Position.Top} className="bubble-handle" />
      <Handle type="target" position={Position.Left} className="bubble-handle" />
      <div className="bubble-circle">
        <span className="bubble-icon">{icon}</span>
        <span className="bubble-type">{nodeType}</span>
      </div>
      <div className="bubble-label" title={label}>{label}</div>
      {sublabel && <div className="bubble-sublabel" title={sublabel}>{sublabel}</div>}
      <div className="node-controls">
        <button className="node-btn expand-btn" title="Click node to expand">+</button>
        {_expanded && (
          <button className="node-btn collapse-btn" onClick={handleCollapse} title="Collapse children">&minus;</button>
        )}
      </div>
      <Handle type="source" position={Position.Bottom} className="bubble-handle" />
      <Handle type="source" position={Position.Right} className="bubble-handle" />
    </div>
  );
}

export const BubbleNodeMemo = memo(BubbleNode);

export const nodeTypes = {
  graphNode: BubbleNodeMemo,
};
