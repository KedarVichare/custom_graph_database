import React, { memo } from 'react';
import { Handle, Position } from '@xyflow/react';

const TYPE_ICONS = {
  Person: '\u{1F464}',
  Email: '\u{2709}',
  Topic: '\u{1F3F7}',
  Thread: '\u{1F4AC}',
  Keyword: '\u{1F511}',
  Org: '\u{1F3E2}',
};

function BubbleNode({ data, selected }) {
  const { label, sublabel, nodeType, color } = data;
  const icon = TYPE_ICONS[nodeType] || '\u{25CF}';

  return (
    <div className={`bubble-node ${selected ? 'selected' : ''}`} style={{ '--node-color': color }}>
      <Handle type="target" position={Position.Top} className="bubble-handle" />
      <Handle type="target" position={Position.Left} className="bubble-handle" />
      <div className="bubble-circle">
        <span className="bubble-icon">{icon}</span>
        <span className="bubble-type">{nodeType}</span>
      </div>
      <div className="bubble-label" title={label}>{label}</div>
      {sublabel && <div className="bubble-sublabel" title={sublabel}>{sublabel}</div>}
      <Handle type="source" position={Position.Bottom} className="bubble-handle" />
      <Handle type="source" position={Position.Right} className="bubble-handle" />
    </div>
  );
}

export const BubbleNodeMemo = memo(BubbleNode);

export const nodeTypes = {
  graphNode: BubbleNodeMemo,
};
