import React, { useEffect, useRef, useState } from 'react';
import { Activity, AlertTriangle, Cpu, Maximize2, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import type { CognitiveEdge, CognitiveNode, EdgePulse, NodeStatus, OperationalState } from '../types';

interface Props {
  nodes: CognitiveNode[];
  edges: CognitiveEdge[];
  pulses: EdgePulse[];
  selectedNodeId: string | null;
  onSelectNode: (id: string | null) => void;
  compact?: boolean;
  operationalState?: OperationalState;
  operationalDetail?: string;
}

const STATUS_COLOR: Record<NodeStatus, string> = {
  idle: '#38bdf8',
  processing: '#22d3ee',
  waiting: '#f59e0b',
  completed: '#10b981',
  error: '#ef4444',
  interrupted: '#f43f5e',
};

export const NeuralCoreCanvas: React.FC<Props> = ({
  nodes,
  edges,
  pulses,
  selectedNodeId,
  onSelectNode,
  compact = false,
  operationalState,
  operationalDetail,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0, moved: false });
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) || null;

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let raf = 0;
    const render = (nowMs: number) => {
      const rect = container.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(300, rect.width);
      const h = Math.max(240, rect.height);
      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      // Subtle aerospace coordinate grid
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.05)';
      ctx.lineWidth = 1;
      const step = 44 * zoom;
      const ox = ((pan.x % step) + step) % step;
      const oy = ((pan.y % step) + step) % step;
      for (let gx = ox; gx < w; gx += step) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }
      for (let gy = oy; gy < h; gy += step) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      const posMap = new Map<string, { x: number; y: number }>();
      for (const n of nodes) {
        const sx = w * 0.5 + (n.x - 0.5) * (w * 0.82) * zoom + pan.x;
        const sy = h * 0.5 + (n.y - 0.5) * (h * 0.80) * zoom + pan.y;
        posMap.set(n.id, { x: sx, y: sy });
      }

      const nowSec = Date.now() / 1000;
      const activePulses = pulses.filter((p) => nowSec - p.timestamp < 3.5);

      // Draw edges
      for (const e of edges) {
        const a = posMap.get(e.source);
        const b = posMap.get(e.target);
        if (!a || !b) continue;
        const isHighlighted =
          selectedNodeId === e.source ||
          selectedNodeId === e.target ||
          hoveredId === e.source ||
          hoveredId === e.target;

        const edgePulses = activePulses.filter((p) => p.edge_id === e.id);
        const hasPulse = edgePulses.length > 0;

        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = hasPulse
          ? 'rgba(34, 211, 238, 0.72)'
          : isHighlighted
          ? 'rgba(59, 130, 246, 0.55)'
          : 'rgba(148, 163, 184, 0.18)';
        ctx.lineWidth = hasPulse ? 2.2 : isHighlighted ? 1.6 : 1.0;
        ctx.stroke();

        // Real event packet pulse traveling along edge
        for (const p of edgePulses) {
          const age = nowSec - p.timestamp;
          const t = (age * 0.85) % 1;
          const px = a.x + (b.x - a.x) * t;
          const py = a.y + (b.y - a.y) * t;
          ctx.beginPath();
          ctx.arc(px, py, 4.2, 0, Math.PI * 2);
          ctx.fillStyle = p.status === 'error' ? '#ef4444' : '#22d3ee';
          ctx.shadowColor = p.status === 'error' ? '#ef4444' : '#22d3ee';
          ctx.shadowBlur = 10;
          ctx.fill();
          ctx.shadowBlur = 0;
        }
      }

      // Draw nodes
      for (const n of nodes) {
        const pt = posMap.get(n.id);
        if (!pt) continue;
        const isCore = n.id === 'cognitive_core';
        const radius = (isCore ? 30 : 20) * Math.max(0.75, Math.min(1.25, zoom));
        const color = STATUS_COLOR[n.status] || '#38bdf8';
        const isSelected = selectedNodeId === n.id;
        const isHovered = hoveredId === n.id;

        // Processing / active aura
        if (n.status === 'processing' || isCore) {
          const pulseScale = n.status === 'processing' ? 1 + 0.22 * Math.sin(nowMs * 0.006) : 1.08;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, radius * pulseScale + 6, 0, Math.PI * 2);
          ctx.fillStyle =
            n.status === 'processing'
              ? 'rgba(34, 211, 238, 0.15)'
              : n.status === 'error'
              ? 'rgba(239, 68, 68, 0.16)'
              : 'rgba(56, 189, 248, 0.07)';
          ctx.fill();
        }

        // Node body
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
        ctx.fillStyle = isSelected ? 'rgba(15, 23, 42, 0.98)' : 'rgba(9, 14, 23, 0.92)';
        ctx.fill();

        ctx.lineWidth = isSelected || isHovered ? 2.6 : 1.6;
        ctx.strokeStyle = color;
        if (n.status === 'interrupted') {
          ctx.setLineDash([4, 3]);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        // Inner core dot
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, isCore ? 7 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();

        // Label
        ctx.font = `${isCore ? 600 : 500} ${isCore ? 12 : 11}px Inter, system-ui, sans-serif`;
        ctx.textAlign = 'center';
        ctx.fillStyle = isSelected || isHovered ? '#f8fafc' : '#cbd5e1';
        ctx.fillText(n.label, pt.x, pt.y + radius + 14);

        if (!compact || isSelected || n.status !== 'idle') {
          ctx.font = '10px "JetBrains Mono", monospace';
          ctx.fillStyle = color;
          ctx.fillText(n.status.toUpperCase(), pt.x, pt.y + radius + 26);
        }
      }

      ctx.restore();
      raf = requestAnimationFrame(render);
    };

    raf = requestAnimationFrame(render);
    return () => cancelAnimationFrame(raf);
  }, [nodes, edges, pulses, selectedNodeId, hoveredId, zoom, pan, compact]);

  const hitTest = (clientX: number, clientY: number): CognitiveNode | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    const w = rect.width;
    const h = rect.height;
    for (const n of nodes) {
      const sx = w * 0.5 + (n.x - 0.5) * (w * 0.82) * zoom + pan.x;
      const sy = h * 0.5 + (n.y - 0.5) * (h * 0.80) * zoom + pan.y;
      const r = (n.id === 'cognitive_core' ? 32 : 22) * Math.max(0.75, Math.min(1.25, zoom));
      if (Math.hypot(mx - sx, my - sy) <= r + 4) return n;
    }
    return null;
  };

  return (
    <div className={`neural-shell ${selectedNode ? 'has-inspector' : ''}`}>
      <div
        ref={containerRef}
        className="neural-canvas-wrap"
        onWheel={(e) => {
          e.preventDefault();
          setZoom((z) => Math.max(0.65, Math.min(2.0, +(z - e.deltaY * 0.001).toFixed(2))));
        }}
        onMouseDown={(e) => {
          setDragging(true);
          dragStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y, moved: false };
        }}
        onMouseMove={(e) => {
          if (dragging) {
            const dx = e.clientX - dragStartRef.current.x;
            const dy = e.clientY - dragStartRef.current.y;
            if (Math.hypot(dx, dy) > 4) dragStartRef.current.moved = true;
            setPan({ x: dragStartRef.current.panX + dx, y: dragStartRef.current.panY + dy });
          } else {
            const hit = hitTest(e.clientX, e.clientY);
            setHoveredId(hit?.id || null);
          }
        }}
        onMouseUp={(e) => {
          setDragging(false);
          if (!dragStartRef.current.moved) {
            const hit = hitTest(e.clientX, e.clientY);
            onSelectNode(hit ? (hit.id === selectedNodeId ? null : hit.id) : null);
          }
        }}
        onMouseLeave={() => setDragging(false)}
      >
        <canvas ref={canvasRef} className="neural-canvas" style={{ cursor: hoveredId ? 'pointer' : dragging ? 'grabbing' : 'grab' }} />

        <div className="neural-hud-top">
          <div className="hud-chip">
            <Cpu size={13} />
            <span>
              {operationalState ? `${operationalState}${operationalDetail ? ` • ${operationalDetail}` : ''}` : `COGNITIVE MESH • ${nodes.length} NODES`}
            </span>
          </div>
          <div className="neural-controls">
            <button type="button" title="Zoom In" onClick={() => setZoom((z) => Math.min(2, +(z + 0.15).toFixed(2)))}><ZoomIn size={14} /></button>
            <button type="button" title="Zoom Out" onClick={() => setZoom((z) => Math.max(0.65, +(z - 0.15).toFixed(2)))}><ZoomOut size={14} /></button>
            <button type="button" title="Reset View" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}><RotateCcw size={14} /></button>
          </div>
        </div>

        <div className="neural-legend">
          {(['idle', 'processing', 'waiting', 'completed', 'error'] as NodeStatus[]).map((st) => (
            <span key={st} className="legend-item">
              <i style={{ background: STATUS_COLOR[st] }} />
              {st}
            </span>
          ))}
        </div>
      </div>

      {selectedNode && (
        <aside className="node-inspector" aria-label="Node Inspector">
          <div className="inspector-head">
            <div>
              <span className="inspector-role">{selectedNode.role}</span>
              <h3>{selectedNode.label}</h3>
            </div>
            <button type="button" className="ghost-btn" onClick={() => onSelectNode(null)}>Close</button>
          </div>

          <div className="inspector-status-row">
            <span className={`status-pill st-${selectedNode.status}`}>{selectedNode.status.toUpperCase()}</span>
            <span className="mono-dim">{selectedNode.event_count} events • {selectedNode.avg_latency_ms} ms avg</span>
          </div>

          <p className="inspector-purpose">{selectedNode.purpose}</p>

          <div className="inspector-block">
            <label>Current Task</label>
            <div className="inspector-value">{selectedNode.current_task}</div>
          </div>

          <div className="inspector-grid-2">
            <div className="inspector-block">
              <label>Inputs</label>
              <ul>{selectedNode.inputs.map((i) => <li key={i}>{i}</li>)}</ul>
            </div>
            <div className="inspector-block">
              <label>Outputs</label>
              <ul>{selectedNode.outputs.map((o) => <li key={o}>{o}</li>)}</ul>
            </div>
          </div>

          <div className="inspector-block">
            <label>Connected Modules</label>
            <div className="chip-row">
              {selectedNode.connected_to.map((cid) => (
                <button key={cid} type="button" className="link-chip" onClick={() => onSelectNode(cid)}>
                  {nodes.find((n) => n.id === cid)?.label || cid}
                </button>
              ))}
            </div>
          </div>

          {selectedNode.error_count > 0 && (
            <div className="inspector-error">
              <AlertTriangle size={14} />
              <span>{selectedNode.error_count} error(s): {selectedNode.last_error || 'Unknown error'}</span>
            </div>
          )}

          <div className="inspector-block">
            <label><Activity size={12} /> Recent Activity</label>
            <div className="inspector-log">
              {selectedNode.recent_activity.length === 0 ? (
                <span className="mono-dim">No recent events observed.</span>
              ) : (
                selectedNode.recent_activity.map((entry, idx) => <div key={idx}>{entry}</div>)
              )}
            </div>
          </div>
        </aside>
      )}
    </div>
  );
};
