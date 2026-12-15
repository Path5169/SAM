import React, { useState } from 'react';
import {
  AlertTriangle,
  Calendar,
  CheckCircle2,
  ExternalLink,
  FileJson,
  FolderOpen,
  Globe,
  KeyRound,
  Lock,
  Mail,
  RefreshCw,
  Rss,
  ShieldCheck,
  Sparkles,
  Unplug,
} from 'lucide-react';
import type { GmailMessageSummary, GmailThreadSummary, IntegrationProvider } from '../types';

interface Props {
  providers: IntegrationProvider[];
  oauthPending: { provider_id: string; auth_url: string; redirect_uri: string } | null;
  onRefresh: () => void;
  onConnect: (providerId: string, credentials: Record<string, string>, scopes: string[], intervalSec: number) => void;
  onStartOAuth: (providerId: string, config: Record<string, string>, scopes: string[], intervalSec: number) => void;
  onDisconnect: (providerId: string) => void;
  onUpdateScopes: (providerId: string, scopes: string[]) => void;
  onConfigure: (providerId: string, enabled: boolean, intervalSec: number) => void;
  onSync: (providerId: string) => void;
  gmailSearchResults: GmailMessageSummary[];
  gmailThread: GmailThreadSummary | null;
  onSearchGmail: (query: string) => void;
  onReadGmailThread: (threadId: string) => void;
}

const OAUTH_CAPABLE = new Set(['google_calendar', 'gmail', 'google_drive', 'google_contacts', 'social_mastodon_rss']);

function providerIcon(id: string, category: string) {
  if (id === 'gmail' || category === 'email') return <Mail size={15} aria-hidden="true" />;
  if (category === 'calendar') return <Calendar size={15} aria-hidden="true" />;
  if (category === 'social') return <Rss size={15} aria-hidden="true" />;
  if (category === 'storage') return <FolderOpen size={15} aria-hidden="true" />;
  return <Globe size={15} aria-hidden="true" />;
}

export const IntegrationsCenter: React.FC<Props> = ({
  providers,
  oauthPending,
  onRefresh,
  onConnect,
  onStartOAuth,
  onDisconnect,
  onUpdateScopes,
  onConfigure,
  onSync,
  gmailSearchResults,
  gmailThread,
  onSearchGmail,
  onReadGmailThread,
}) => {
  const [selectedId, setSelectedId] = useState<string | null>(providers[0]?.id || null);
  const [filterMode, setFilterMode] = useState<'all' | 'connected' | 'available'>('all');
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [oauthValues, setOauthValues] = useState<Record<string, string>>({ instance_url: 'https://mastodon.social' });
  const [authMode, setAuthMode] = useState<'oauth' | 'direct'>('oauth');
  const [draftScopes, setDraftScopes] = useState<string[] | null>(null);
  const [draftInterval, setDraftInterval] = useState<number>(300);
  const [jsonImportOpen, setJsonImportOpen] = useState(false);
  const [jsonError, setJsonError] = useState<string | null>(null);
  const [jsonNotice, setJsonNotice] = useState<string | null>(null);
  const [gmailQuery, setGmailQuery] = useState('in:inbox');

  React.useEffect(() => {
    if (!selectedId && providers.length > 0) {
      setSelectedId(providers[0].id);
    }
  }, [providers, selectedId]);

  const filteredProviders = providers.filter((p) => {
    if (filterMode === 'connected') return p.connected;
    if (filterMode === 'available') return !p.connected;
    return true;
  });

  const selected = providers.find((p) => p.id === selectedId) || filteredProviders[0] || providers[0] || null;

  const selectProvider = (p: IntegrationProvider) => {
    setSelectedId(p.id);
    const defaults: Record<string, string> = {};
    for (const f of p.auth_fields) {
      if (f.default) defaults[f.key] = f.default;
    }
    setFormValues(defaults);
    setDraftScopes(p.connected ? p.granted_scopes : p.requested_scopes.filter((s) => s.required).map((s) => s.id));
    setDraftInterval(p.sync_interval_seconds || 300);
    setJsonError(null);
    setJsonNotice(null);
    if (p.saved_oauth_client_id && (p.id === 'gmail' || p.id === 'google_calendar')) {
      setOauthValues((prev) => ({
        ...prev,
        client_id: prev.client_id || p.saved_oauth_client_id || '',
      }));
    }
    if (p.id === 'social_mastodon_rss') {
      setAuthMode('direct');
    } else if (OAUTH_CAPABLE.has(p.id)) {
      setAuthMode('oauth');
    }
  };

  const parseGoogleCredentialsJson = (rawText: string) => {
    setJsonError(null);
    setJsonNotice(null);
    try {
      const parsed = JSON.parse(rawText);
      const block = parsed.installed || parsed.web || parsed;
      if (!block?.client_id) {
        setJsonError('Could not find "client_id" in JSON. Download a Desktop OAuth client JSON from Google Cloud Console.');
        return;
      }
      setOauthValues((prev) => ({
        ...prev,
        client_id: String(block.client_id || ''),
        client_secret: String(block.client_secret || ''),
        credentials_json: rawText,
      }));
      setJsonNotice('Loaded Google OAuth2 Client ID & Secret from credentials.json.');
      setJsonImportOpen(false);
    } catch {
      setJsonError('Invalid JSON format. Paste the full contents of credentials.json.');
    }
  };

  const handleJsonFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        parseGoogleCredentialsJson(reader.result);
      }
    };
    reader.readAsText(file);
  };

  const activeScopes =
    draftScopes ??
    (selected?.connected
      ? selected.granted_scopes
      : selected?.requested_scopes.filter((s) => s.required).map((s) => s.id) || []);

  const toggleScope = (scopeId: string) => {
    const next = activeScopes.includes(scopeId)
      ? activeScopes.filter((s) => s !== scopeId)
      : [...activeScopes, scopeId];
    setDraftScopes(next);
    if (selected?.connected) {
      onUpdateScopes(selected.id, next);
    }
  };

  const connectedCount = providers.filter((p) => p.connected).length;

  return (
    <div className="panel-shell">
      <div className="panel-header">
        <div>
          <h2>Integration &amp; Permission Center</h2>
          <p>
            Authorize external services with 1-click presets, OAuth2 PKCE, or read-only local connectors encrypted via Windows DPAPI.
          </p>
        </div>
        <div className="panel-header-actions">
          <span className="os-badge st-connected">
            <ShieldCheck size={12} aria-hidden="true" /> {connectedCount}/{providers.length} Active
          </span>
          <button type="button" className="cmd-btn" onClick={onRefresh}>
            <RefreshCw size={13} aria-hidden="true" /> Refresh
          </button>
        </div>
      </div>

      <div className="filter-tabs" role="tablist" aria-label="Filter integrations">
        <button
          type="button"
          role="tab"
          aria-selected={filterMode === 'all'}
          className={`filter-tab ${filterMode === 'all' ? 'active' : ''}`}
          onClick={() => setFilterMode('all')}
        >
          All ({providers.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={filterMode === 'connected'}
          className={`filter-tab ${filterMode === 'connected' ? 'active' : ''}`}
          onClick={() => setFilterMode('connected')}
        >
          Connected ({connectedCount})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={filterMode === 'available'}
          className={`filter-tab ${filterMode === 'available' ? 'active' : ''}`}
          onClick={() => setFilterMode('available')}
        >
          Available ({providers.length - connectedCount})
        </button>
      </div>

      <div className="split-pane">
        <div className="pane-list">
          {filteredProviders.length === 0 ? (
            <div className="empty-state">No services match this filter.</div>
          ) : filteredProviders.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`task-list-item integration-item ${selected?.id === p.id ? 'active' : ''}`}
              onClick={() => selectProvider(p)}
            >
              <div className="task-item-top">
                <span className="integration-cat-label">
                  {providerIcon(p.id, p.category)}
                  <span>{p.category.toUpperCase()}</span>
                </span>
                <span className={`status-pill st-${p.status}`}>{p.status}</span>
              </div>
              <div className="task-item-obj">{p.name}</div>
              <div className="mono-dim">{p.connected ? p.account_label || 'Connected' : 'Ready to connect'}</div>
            </button>
          ))}
        </div>

        <div className="pane-detail">
          {!selected ? (
            <div className="empty-state">Select an integration provider to configure permissions and credentials.</div>
          ) : (
            <div className="task-detail-card">
              <div className="task-detail-head">
                <div className="integration-head-title">
                  <span className="act-badge">
                    {providerIcon(selected.id, selected.category)} {selected.category.toUpperCase()} • {selected.vault_backend}
                  </span>
                  <h3>{selected.name}</h3>
                </div>
                <span className={`status-pill st-${selected.status}`}>{selected.status.toUpperCase()}</span>
              </div>

              <p className="inspector-purpose">{selected.description}</p>

              <div className="inspector-block">
                <label>
                  <ShieldCheck size={12} aria-hidden="true" /> Current Access Boundary
                </label>
                <div className="inspector-value">{selected.accessible_data_summary}</div>
              </div>

              {selected.last_error && (
                <div className="inspector-error" role="alert">
                  <AlertTriangle size={14} aria-hidden="true" />
                  <span>{selected.last_error}</span>
                </div>
              )}

              <div className="inspector-block">
                <label>Requested Permissions &amp; Scopes</label>
                <div className="scope-list">
                  {selected.requested_scopes.map((sc) => {
                    const checked = activeScopes.includes(sc.id);
                    return (
                      <label key={sc.id} className="scope-row">
                        <input type="checkbox" checked={checked} onChange={() => toggleScope(sc.id)} />
                        <div>
                          <div className="scope-title">
                            <span>{sc.label}</span>
                            {sc.sensitive && <span className="act-badge warn">Sensitive</span>}
                          </div>
                          <div className="mono-dim">{sc.description}</div>
                        </div>
                      </label>
                    );
                  })}
                </div>
              </div>

              {!selected.connected ? (
                <div className="auth-form">
                  {OAUTH_CAPABLE.has(selected.id) && (
                    <div className="filter-tabs" style={{ marginBottom: 4 }}>
                      <button
                        type="button"
                        className={`filter-tab ${authMode === 'oauth' ? 'active' : ''}`}
                        onClick={() => setAuthMode('oauth')}
                      >
                        OAuth2 Browser Flow (PKCE)
                      </button>
                      <button
                        type="button"
                        className={`filter-tab ${authMode === 'direct' ? 'active' : ''}`}
                        onClick={() => setAuthMode('direct')}
                      >
                        {selected.id === 'social_mastodon_rss' ? '1-Click RSS / Token' : 'Direct Token / Feed URL'}
                      </button>
                    </div>
                  )}

                  {OAUTH_CAPABLE.has(selected.id) && authMode === 'oauth' ? (
                    <form
                      className="auth-form"
                      onSubmit={(e) => {
                        e.preventDefault();
                        onStartOAuth(selected.id, oauthValues, activeScopes, draftInterval);
                      }}
                    >
                      <div className="auth-note">
                        <Lock size={13} aria-hidden="true" />
                        <span>
                          Uses OAuth2 PKCE on <code>http://127.0.0.1:8765/oauth/callback</code>. Tokens are encrypted via Windows DPAPI.
                          {selected.id === 'gmail' && ' Tip: Want instant setup without Google Cloud Console? Use "Email Intelligence (IMAP)" with a Gmail App Password.'}
                        </span>
                      </div>

                      {selected.id === 'google_calendar' || selected.id === 'gmail' ? (
                        <>
                          <div className="preset-bar">
                            <button
                              type="button"
                              className="preset-chip"
                              onClick={() => setJsonImportOpen((v) => !v)}
                            >
                              <FileJson size={12} aria-hidden="true" />
                              {jsonImportOpen ? 'Hide credentials.json Importer' : 'Import / Paste credentials.json'}
                            </button>
                            <label className="preset-chip" style={{ cursor: 'pointer' }}>
                              <FileJson size={12} aria-hidden="true" />
                              Upload .json File
                              <input
                                type="file"
                                accept=".json,application/json"
                                onChange={handleJsonFileUpload}
                                style={{ display: 'none' }}
                              />
                            </label>
                          </div>

                          {jsonImportOpen && (
                            <div className="form-field">
                              <label>Paste Google Cloud Desktop OAuth `credentials.json`</label>
                              <textarea
                                className="json-paste-area"
                                rows={4}
                                placeholder='{"installed":{"client_id":"...","client_secret":"..."}}'
                                onChange={(e) => {
                                  if (e.target.value.trim().startsWith('{')) {
                                    parseGoogleCredentialsJson(e.target.value);
                                  }
                                }}
                              />
                            </div>
                          )}

                          {jsonError && (
                            <div className="inspector-error" role="alert">
                              <AlertTriangle size={14} aria-hidden="true" />
                              <span>{jsonError}</span>
                            </div>
                          )}
                          {jsonNotice && (
                            <div className="inspector-success">
                              <CheckCircle2 size={14} aria-hidden="true" />
                              <span>{jsonNotice}</span>
                            </div>
                          )}

                          <div className="form-field">
                            <label>Google OAuth2 Client ID *</label>
                            <input
                              type="text"
                              required
                              placeholder="1234567890-abc.apps.googleusercontent.com"
                              value={oauthValues.client_id || selected.saved_oauth_client_id || ''}
                              onChange={(e) => setOauthValues((prev) => ({ ...prev, client_id: e.target.value }))}
                            />
                          </div>
                          <div className="form-field">
                            <label>Google OAuth2 Client Secret (optional for Desktop app)</label>
                            <input
                              type="password"
                              placeholder="GOCSPX-..."
                              value={oauthValues.client_secret || ''}
                              onChange={(e) => setOauthValues((prev) => ({ ...prev, client_secret: e.target.value }))}
                            />
                          </div>
                        </>
                      ) : (
                        <div className="form-field">
                          <label>Mastodon Instance URL *</label>
                          <input
                            type="text"
                            required
                            placeholder="https://mastodon.social"
                            value={oauthValues.instance_url || 'https://mastodon.social'}
                            onChange={(e) => setOauthValues((prev) => ({ ...prev, instance_url: e.target.value }))}
                          />
                        </div>
                      )}
                      <button type="submit" className="cmd-btn primary">
                        <ExternalLink size={14} aria-hidden="true" /> Authorize in Browser (OAuth2 PKCE)
                      </button>

                      {oauthPending?.provider_id === selected.id && (
                        <div className="inspector-warn">
                          <span>
                            Waiting for callback on <code>{oauthPending.redirect_uri}</code>.{' '}
                            <a href={oauthPending.auth_url} target="_blank" rel="noreferrer" style={{ color: '#22d3ee' }}>
                              Open Authorization Page
                            </a>
                          </span>
                        </div>
                      )}
                    </form>
                  ) : (
                    <form
                      className="auth-form"
                      onSubmit={(e) => {
                        e.preventDefault();
                        onConnect(selected.id, formValues, activeScopes, draftInterval);
                      }}
                    >
                      <div className="auth-note">
                        <Lock size={13} aria-hidden="true" />
                        <span>{selected.auth_instructions}</span>
                      </div>

                      {selected.quick_presets && selected.quick_presets.length > 0 && (
                        <div className="form-field">
                          <label>
                            <Sparkles size={11} aria-hidden="true" /> 1-Click Quick Presets
                          </label>
                          <div className="preset-bar">
                            {selected.quick_presets.map((preset) => (
                              <button
                                key={preset.label}
                                type="button"
                                className="preset-chip"
                                onClick={() => setFormValues((prev) => ({ ...prev, ...preset.fields }))}
                              >
                                {preset.label}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {selected.auth_fields.map((f) => (
                        <div key={f.key} className="form-field">
                          <label>
                            {f.label}
                            {f.required ? ' *' : ''}
                          </label>
                          <input
                            type={f.secret ? 'password' : 'text'}
                            required={f.required}
                            placeholder={f.placeholder}
                            value={formValues[f.key] ?? f.default ?? ''}
                            onChange={(e) => setFormValues((prev) => ({ ...prev, [f.key]: e.target.value }))}
                          />
                        </div>
                      ))}
                      <div className="form-field">
                        <label>Sync Frequency (seconds, min {selected.rate_limit_seconds}s)</label>
                        <input
                          type="number"
                          min={selected.rate_limit_seconds}
                          value={draftInterval}
                          onChange={(e) => setDraftInterval(Number(e.target.value) || 300)}
                        />
                      </div>
                      <button type="submit" className="cmd-btn primary">
                        <KeyRound size={14} aria-hidden="true" /> Authorize &amp; Encrypt in DPAPI Vault
                      </button>
                    </form>
                  )}
                </div>
              ) : (
                <div className="connected-controls">
                  <div className="inspector-grid-2">
                    <div className="inspector-block">
                      <label>Last Sync</label>
                      <div className="mono-dim">
                        {selected.last_sync_at ? new Date(selected.last_sync_at * 1000).toLocaleString() : 'Never synced yet'}
                      </div>
                    </div>
                    <div className="inspector-block">
                      <label>Items Ingested</label>
                      <div className="mono-dim">{selected.items_count}</div>
                    </div>
                  </div>
                  <div className="task-controls">
                    <button type="button" className="cmd-btn primary" onClick={() => onSync(selected.id)}>
                      <RefreshCw size={14} aria-hidden="true" /> Sync Now
                    </button>
                    <button
                      type="button"
                      className="cmd-btn"
                      onClick={() => onConfigure(selected.id, !selected.enabled, selected.sync_interval_seconds)}
                    >
                      <CheckCircle2 size={14} aria-hidden="true" />{' '}
                      {selected.enabled ? 'Pause Background Sync' : 'Resume Background Sync'}
                    </button>
                    <button type="button" className="cmd-btn danger" onClick={() => onDisconnect(selected.id)}>
                      <Unplug size={14} aria-hidden="true" /> Disconnect &amp; Revoke
                    </button>
                  </div>
                  {selected.id === 'gmail' && (
                    <div className="inspector-block" style={{ marginTop: 16 }}>
                      <label>Read-only Gmail Search</label>
                      <div className="task-controls">
                        <input
                          type="text"
                          value={gmailQuery}
                          onChange={(e) => setGmailQuery(e.target.value)}
                          placeholder="in:inbox is:unread"
                          aria-label="Gmail search query"
                          style={{ flex: 1, minWidth: 180 }}
                        />
                        <button
                          type="button"
                          className="cmd-btn primary"
                          onClick={() => onSearchGmail(gmailQuery)}
                          disabled={!gmailQuery.trim()}
                        >
                          Search
                        </button>
                      </div>
                      <div className="ctx-list" style={{ marginTop: 10 }}>
                        {gmailSearchResults.length === 0 ? (
                          <div className="ctx-empty">No search results yet.</div>
                        ) : gmailSearchResults.map((message) => (
                          <div key={message.id} className="ctx-item">
                            <div className="ctx-item-text">
                              <strong>{message.subject}</strong>
                              <div className="mono-meta">{message.from} · {message.date || 'Unknown date'}</div>
                              <div>{message.snippet || 'No snippet available.'}</div>
                            </div>
                            <button
                              type="button"
                              className="cmd-btn"
                              onClick={() => onReadGmailThread(message.thread_id)}
                              disabled={!message.thread_id}
                            >
                              Thread
                            </button>
                          </div>
                        ))}
                      </div>
                      {gmailThread && (
                        <div className="inspector-value" style={{ marginTop: 10 }}>
                          <strong>Thread {gmailThread.id}</strong>
                          {gmailThread.messages.map((message) => (
                            <div key={message.id} style={{ marginTop: 8 }}>
                              <div><strong>{message.subject}</strong> · {message.from}</div>
                              <div>{message.snippet || 'No snippet available.'}</div>
                            </div>
                          ))}
                        </div>
                      )}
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
