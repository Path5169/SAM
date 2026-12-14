import React from 'react';
import { Bell, CheckCheck, Sparkles, X } from 'lucide-react';
import type { IntelligenceItem, NotificationItem } from '../types';

interface Props {
  notifications: NotificationItem[];
  feed: IntelligenceItem[];
  onMarkAllRead: () => void;
  onDismiss: (id: string) => void;
  onRefresh: () => void;
}

export const NotificationsCenter: React.FC<Props> = ({
  notifications,
  feed,
  onMarkAllRead,
  onDismiss,
  onRefresh,
}) => {
  return (
    <div className="panel-shell">
      <div className="panel-header">
        <div>
          <h2>Proactive Intelligence & Notifications</h2>
          <p>Prioritized, deduplicated alerts with transparent explanations and authorized integration summaries.</p>
        </div>
        <div className="task-controls">
          <button type="button" className="cmd-btn" onClick={onMarkAllRead}><CheckCheck size={14} /> Mark All Read</button>
          <button type="button" className="cmd-btn" onClick={onRefresh}>Refresh</button>
        </div>
      </div>

      <div className="split-pane">
        <div className="pane-detail">
          <h3 className="subhead"><Bell size={14} /> Proactive Alerts ({notifications.length})</h3>
          {notifications.length === 0 ? (
            <div className="empty-state">No active notifications. SAM will alert you only when something requires attention.</div>
          ) : (
            <div className="notif-list">
              {notifications.map((n) => (
                <div key={n.id} className={`notif-card prio-${n.priority} ${n.read ? 'read' : 'unread'}`}>
                  <div className="notif-top">
                    <span className={`status-pill prio-${n.priority}`}>{n.priority.toUpperCase()}</span>
                    <span className="act-badge">{n.source}</span>
                    <span className="mono-dim">{new Date(n.created_at * 1000).toLocaleTimeString()}</span>
                    <button type="button" className="ghost-btn" onClick={() => onDismiss(n.id)} title="Dismiss"><X size={13} /></button>
                  </div>
                  <div className="notif-title">{n.title}</div>
                  <div className="notif-msg">{n.message}</div>
                  <div className="notif-why"><strong>Why SAM notified you:</strong> {n.why}</div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="pane-detail">
          <h3 className="subhead"><Sparkles size={14} /> Intelligence Feed ({feed.length})</h3>
          {feed.length === 0 ? (
            <div className="empty-state">No ingested items yet. Authorize an integration in the Integrations tab to begin monitoring.</div>
          ) : (
            <div className="notif-list">
              {feed.map((item) => (
                <div key={item.id} className="notif-card">
                  <div className="notif-top">
                    <span className="act-badge">{item.category.toUpperCase()}</span>
                    <span className={`status-pill prio-${item.priority}`}>{item.priority}</span>
                    <span className="mono-dim">{new Date(item.timestamp * 1000).toLocaleTimeString()}</span>
                  </div>
                  <div className="notif-title">{item.title}</div>
                  <div className="notif-msg">{item.summary}</div>
                  {item.sender && <div className="mono-dim">From: {item.sender}</div>}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
