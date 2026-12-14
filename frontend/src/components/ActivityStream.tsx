import React, { useMemo, useState } from 'react';
import { Activity, AlertCircle, CheckCircle2, Clock, Radio, ShieldAlert } from 'lucide-react';
import type { ActivityEntry } from '../types';

interface Props {
  activities: ActivityEntry[];
  onRefresh: () => void;
}

const CATEGORIES = [
  { id: 'all', label: 'All' },
  { id: 'active', label: 'Active' },
  { id: 'monitoring', label: 'Monitoring' },
  { id: 'scheduled', label: 'Scheduled' },
  { id: 'completed', label: 'Completed' },
  { id: 'failed', label: 'Failed' },
  { id: 'waiting_permission', label: 'Awaiting Permission' },
];

export const ActivityStream: React.FC<Props> = ({ activities, onRefresh }) => {
  const [filter, setFilter] = useState('all');

  const filtered = useMemo(() => {
    if (filter === 'all') return activities;
    return activities.filter((a) => a.category === filter || (filter === 'waiting_permission' && a.status === 'waiting'));
  }, [activities, filter]);

  const iconFor = (entry: ActivityEntry) => {
    if (entry.category === 'failed' || entry.status === 'error') return <AlertCircle size={14} className="tx-err" />;
    if (entry.status === 'waiting' || entry.category === 'waiting_permission') return <ShieldAlert size={14} className="tx-warn" />;
    if (entry.category === 'monitoring') return <Radio size={14} className="tx-cyan" />;
    if (entry.category === 'completed' || entry.status === 'completed') return <CheckCircle2 size={14} className="tx-ok" />;
    if (entry.category === 'scheduled') return <Clock size={14} className="tx-blue" />;
    return <Activity size={14} className="tx-cyan" />;
  };

  return (
    <div className="panel-shell">
      <div className="panel-header">
        <div>
          <h2>Real-Time Activity & Cognitive Transparency</h2>
          <p>Live operational stream across SAM modules, background monitors, and authorized integrations.</p>
        </div>
        <button type="button" className="cmd-btn" onClick={onRefresh}>Refresh</button>
      </div>

      <div className="filter-tabs">
        {CATEGORIES.map((c) => (
          <button
            key={c.id}
            type="button"
            className={`filter-tab ${filter === c.id ? 'active' : ''}`}
            onClick={() => setFilter(c.id)}
          >
            {c.label}
          </button>
        ))}
      </div>

      <div className="activity-list">
        {filtered.length === 0 ? (
          <div className="empty-state">No operations recorded for this filter yet.</div>
        ) : (
          filtered.map((item, idx) => (
            <div key={item.id || `${item.timestamp}-${idx}`} className={`activity-row st-${item.status}`}>
              <div className="act-icon">{iconFor(item)}</div>
              <div className="act-body">
                <div className="act-title-line">
                  <span className="act-action">{item.action}</span>
                  <span className="act-badge">{item.module}</span>
                  {item.integration && <span className="act-badge int">{item.integration}</span>}
                </div>
                {item.error && <div className="act-error">{item.error}</div>}
              </div>
              <div className="act-meta">
                {item.duration_ms != null && <span className="mono-dim">{item.duration_ms} ms</span>}
                <span className={`status-pill st-${item.status}`}>{item.status}</span>
                <span className="mono-dim">{new Date(item.timestamp * 1000).toLocaleTimeString()}</span>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
