import React, { useState } from 'react';
import { Check, Pause, Play, ShieldAlert, X, XCircle } from 'lucide-react';
import type { TaskRecord } from '../types';

interface Props {
  tasks: TaskRecord[];
  onRefresh: () => void;
  onApprove: (taskId: string) => void;
  onDeny: (taskId: string) => void;
  onPause: (taskId: string) => void;
  onResume: (taskId: string) => void;
  onCancel: (taskId: string) => void;
}

const LIFECYCLE_STAGES = ['RECEIVED', 'PLANNING', 'EXECUTING', 'EVALUATING', 'COMPLETED'];

function stageIndex(status: string): number {
  const s = status.toUpperCase();
  if (s === 'RECEIVED' || s === 'UNDERSTANDING') return 0;
  if (s === 'PLANNING' || s === 'RISK_ASSESSMENT' || s === 'READY') return 1;
  if (s === 'EXECUTING' || s === 'OBSERVING' || s === 'AWAITING_APPROVAL' || s === 'PAUSED' || s === 'REPLANNING') return 2;
  if (s === 'EVALUATING') return 3;
  return 4;
}

function friendlyStatus(status: string): string {
  switch (status.toUpperCase()) {
    case 'AWAITING_APPROVAL': return 'Needs Approval';
    case 'EXECUTING': return 'In Progress';
    case 'PLANNING': return 'Planning';
    case 'EVALUATING': return 'Verifying';
    case 'COMPLETED': return 'Completed';
    case 'PARTIALLY_COMPLETED': return 'Partial';
    case 'FAILED': return 'Failed';
    case 'CANCELLED': return 'Cancelled';
    case 'PAUSED': return 'Paused';
    default: return status;
  }
}

export const TaskInspector: React.FC<Props> = ({
  tasks,
  onRefresh,
  onApprove,
  onDeny,
  onPause,
  onResume,
  onCancel,
}) => {
  const [selectedId, setSelectedId] = useState<string | null>(tasks[0]?.task_id || null);
  const [showTechnical, setShowTechnical] = useState(false);
  React.useEffect(() => {
    if (!selectedId && tasks.length > 0) {
      setSelectedId(tasks[0].task_id);
    }
  }, [tasks, selectedId]);
  const selected = tasks.find((t) => t.task_id === selectedId) || tasks[0] || null;

  return (
    <div className="panel-shell">
      <div className="panel-header">
        <div>
          <h2>Tasks</h2>
          <p>Track what SAM is working on, approve sensitive actions, and review outcomes.</p>
        </div>
        <button type="button" className="cmd-btn" onClick={onRefresh}>Refresh</button>
      </div>

      <div className="split-pane">
        <div className="pane-list">
          {tasks.length === 0 ? (
            <div className="empty-state">No autonomous tasks recorded yet.</div>
          ) : (
            tasks.map((t) => {
              const steps = t.plan?.steps || [];
              const doneSteps = steps.filter((s) => s.status === 'completed' || s.status === 'done').length;
              return (
                <button
                  key={t.task_id}
                  type="button"
                  className={`task-list-item ${selected?.task_id === t.task_id ? 'active' : ''}`}
                  onClick={() => setSelectedId(t.task_id)}
                >
                  <div className="task-item-obj">{t.objective}</div>
                  <div className="task-item-top" style={{ marginTop: 4 }}>
                    <span className="mono-dim" style={{ fontSize: '10.5px', opacity: 0.65 }}>{t.task_id}</span>
                    <span className={`status-pill st-${t.status.toLowerCase()}`}>{t.status}</span>
                  </div>
                  {steps.length > 0 && (
                    <div className="mono-dim">Steps: {doneSteps}/{steps.length}</div>
                  )}
                </button>
              );
            })
          )}
        </div>

        <div className="pane-detail">
          {!selected ? (
            <div className="empty-state">Select a task to inspect its lifecycle and controls.</div>
          ) : (
            <div className="task-detail-card">
              <div className="task-detail-head">
                <div>
                  <span className="mono-dim">{selected.task_id}</span>
                  <h3>{selected.objective}</h3>
                </div>
                <span className={`status-pill st-${selected.status.toLowerCase()}`}>{selected.status}</span>
              </div>

              <div className="lifecycle-bar">
                {LIFECYCLE_STAGES.map((stage, idx) => {
                  const cur = stageIndex(selected.status);
                  const upperStatus = selected.status.toUpperCase();
                  const cls =
                    upperStatus === 'FAILED' && idx === cur
                      ? 'failed'
                      : idx < cur || upperStatus === 'COMPLETED'
                      ? 'done'
                      : idx === cur
                      ? 'active'
                      : '';
                  return (
                    <div key={stage} className={`lifecycle-step ${cls}`}>
                      <span className="lc-dot" />
                      <span>{stage === 'EVALUATING' ? 'VERIFYING' : stage === 'RECEIVED' ? 'REQUESTED' : stage}</span>
                    </div>
                  );
                })}
              </div>

              <div className="task-controls">
                {selected.status === 'AWAITING_APPROVAL' && (
                  <>
                    <button type="button" className="cmd-btn primary" onClick={() => onApprove(selected.task_id)}>
                      <Check size={14} /> Approve Execution
                    </button>
                    <button type="button" className="cmd-btn danger" onClick={() => onDeny(selected.task_id)}>
                      <X size={14} /> Deny
                    </button>
                  </>
                )}
                {selected.status === 'PAUSED' && (
                  <button type="button" className="cmd-btn primary" onClick={() => onResume(selected.task_id)}>
                    <Play size={14} /> Resume
                  </button>
                )}
                {['EXECUTING', 'PLANNING', 'READY'].includes(selected.status) && (
                  <button type="button" className="cmd-btn" onClick={() => onPause(selected.task_id)}>
                    <Pause size={14} /> Pause
                  </button>
                )}
                {!['COMPLETED', 'PARTIALLY_COMPLETED', 'FAILED', 'CANCELLED'].includes(selected.status.toUpperCase()) && (
                  <button type="button" className="cmd-btn danger" onClick={() => onCancel(selected.task_id)}>
                    <XCircle size={14} /> Cancel Task
                  </button>
                )}
              </div>

              {selected.status === 'AWAITING_APPROVAL' && selected.metadata?.pending_approval && (
                <div className="inspector-warn">
                  <ShieldAlert size={15} />
                  <span>
                    Permission required for tool <code>{selected.metadata.pending_approval.tool}</code>:{' '}
                    {selected.metadata.pending_approval.reason || 'Consequential action'}
                  </span>
                </div>
              )}

              {selected.error && (
                <div className="inspector-error">{selected.error}</div>
              )}

              <div className="inspector-block">
                <label>Execution Steps</label>
                {selected.plan?.steps && selected.plan.steps.length > 0 ? (
                  <div className="steps-list">
                    {selected.plan.steps.map((s, idx) => (
                      <div key={s.step_id || idx} className="step-row">
                        <span className="mono-dim">#{idx + 1}</span>
                        <span className="step-desc">{s.description || s.action_type || 'Step'}</span>
                        {s.target && <code className="step-target">{s.target}</code>}
                        <span className={`status-pill st-${(s.status || 'pending').toLowerCase()}`}>{s.status || 'pending'}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="mono-dim">No step breakdown available.</div>
                )}
              </div>

              {selected.evidence && selected.evidence.length > 0 && (
                <div className="inspector-block">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                    <label style={{ margin: 0 }}>Outcome & Evidence</label>
                    <button type="button" className="cmd-btn" onClick={() => setShowTechnical((v) => !v)}>
                      {showTechnical ? 'Hide Technical Details' : 'Technical Details'}
                    </button>
                  </div>
                  {showTechnical && (
                    <div className="inspector-log">
                      <div style={{ opacity: 0.7, marginBottom: '4px' }}>Task ID: {selected.task_id} · Status: {friendlyStatus(selected.status)}</div>
                      {selected.evidence.map((ev: any, i: number) => (
                        <div key={i}>
                          {typeof ev === 'string'
                            ? ev
                            : `${ev.step_id ? `[${ev.step_id}] ` : ''}${ev.target || 'step'} — ${ev.succeeded === false ? 'FAILED' : 'OK'}${ev.result !== undefined ? `: ${typeof ev.result === 'string' ? ev.result : JSON.stringify(ev.result)}` : ''}`}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
