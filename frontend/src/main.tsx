import React, { Component, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ReactDOM from 'react-dom/client';
import {
  Activity,
  Bell,
  Cpu,
  Database,
  HardDrive,
  ListChecks,
  Plug,
  Settings,
  ShieldAlert,
  Smartphone,
  Sparkles,
  Volume2,
  Zap,
} from 'lucide-react';
import './styles.css';
import type {
  ActivityEntry,
  CognitiveTopology,
  CommandTab,
  GmailMessageSummary,
  GmailThreadSummary,
  IntegrationProvider,
  IntelligenceItem,
  MemoryStats,
  Message,
  ModelEntry,
  NotificationItem,
  TaskRecord,
  TelemetryData,
} from './types';
import { SpatialNeuralCore } from './components/SpatialNeuralCore';
import { CommandSurface } from './components/CommandSurface';
import { BootSequence } from './components/BootSequence';
import { ActivityStream } from './components/ActivityStream';
import { TaskInspector } from './components/TaskInspector';
import { IntegrationsCenter } from './components/IntegrationsCenter';
import { NotificationsCenter } from './components/NotificationsCenter';
import { DeviceConnections, type NetworkStatusInfo, type PairedDevice, type PairingSessionState } from './components/DeviceConnections';

class SamErrorBoundary extends Component<{ children: React.ReactNode }, { hasError: boolean; error: string }> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, error: '' };
  }
  static getDerivedStateFromError(err: Error) {
    return { hasError: true, error: err?.message || String(err) };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="os-fatal">
          <h2>SAM Recovery</h2>
          <p>{this.state.error}</p>
          <button type="button" className="cmd-btn primary" onClick={() => window.location.reload()}>
            Reload Interface
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

const PROACTIVITY_LEVELS: Record<number, { label: string; desc: string }> = {
  1: { label: 'Reactive', desc: 'Responds when you interact; suppresses unsolicited initiations and briefings.' },
  2: { label: 'Attentive', desc: 'Notices important events and delivers quiet notifications without interrupting.' },
  3: { label: 'Proactive', desc: 'Suggests actions, follows up on tasks, and provides return briefings.' },
  4: { label: 'Highly Proactive', desc: 'Actively monitors authorized sources and follows up on ongoing work.' },
  5: { label: 'Autonomous', desc: 'Takes initiative across authorized workflows within existing permission policies.' },
};

const EFFORT_LEVELS: Record<number, { label: string; desc: string }> = {
  1: { label: 'Quick', desc: 'Minimal reasoning and fast responses (6 max steps, 10 tool calls).' },
  2: { label: 'Balanced', desc: 'Appropriate reasoning, tool budget, and verification (15 steps, 25 tools).' },
  3: { label: 'Thorough', desc: 'More context gathering, planning, and verification (25 steps, 50 tools).' },
  4: { label: 'Deep', desc: 'Detailed investigation, deeper reasoning, stronger validation (35 steps, 75 tools).' },
  5: { label: 'Maximum', desc: 'Comprehensive reasoning, research, and execution budget (50 steps, 100 tools).' },
};

const cleanModelName = (id: string) => (id || '').replace(/^ollama:/i, '');

function SamOS() {
  const [tab, setTab] = useState<CommandTab>('overview');
  const [bootDone, setBootDone] = useState(false);
  const [wsState, setWsState] = useState<'connecting' | 'connected' | 'disconnected'>('connecting');
  const [notice, setNotice] = useState<string | null>(null);
  const [pendingApproval, setPendingApproval] = useState<{ title: string; detail: string; risk?: string } | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  const [topology, setTopology] = useState<CognitiveTopology>({ nodes: [], edges: [], pulses: [], activity: [] });
  const [activities, setActivities] = useState<ActivityEntry[]>([]);
  const [tasks, setTasks] = useState<TaskRecord[]>([]);
  const [providers, setProviders] = useState<IntegrationProvider[]>([]);
  const [gmailSearchResults, setGmailSearchResults] = useState<GmailMessageSummary[]>([]);
  const [gmailThread, setGmailThread] = useState<GmailThreadSummary | null>(null);
  const [oauthPending, setOauthPending] = useState<{ provider_id: string; auth_url: string; redirect_uri: string } | null>(null);
  const [feed, setFeed] = useState<IntelligenceItem[]>([]);
  const [notifications, setNotifications] = useState<NotificationItem[]>([]);
  const [unreadNotifs, setUnreadNotifs] = useState(0);
  const [pairedDevices, setPairedDevices] = useState<PairedDevice[]>([]);
  const [pairingSession, setPairingSession] = useState<PairingSessionState | null>(null);
  const [networkStatus, setNetworkStatus] = useState<NetworkStatusInfo | null>(null);
  const [mobileScreenFrame, setMobileScreenFrame] = useState<{ deviceId: string; frameB64: string; timestamp: number } | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetryData>({
    gpu_name: 'Detecting…',
    gpu_util: 0,
    vram_total: 0,
    vram_used: 0,
    vram_free: 0,
    ram_total: 0,
    ram_used: 0,
    cpu_percent: 0,
    task_queue_depth: 0,
    resident_model: 'Connecting…',
    emergency_stopped: false,
    autonomy_mode: 'auto',
  });

  const [memoryStats, setMemoryStats] = useState<MemoryStats>({
    working_focus: 'None',
    scratchpad_slots: 0,
    episodic_traces: 0,
    semantic_facts: 0,
    kg_nodes: 0,
    kg_edges: 0,
  });
  const [memoryNote, setMemoryNote] = useState<string | null>(null);
  const [proactivityLevel, setProactivityLevel] = useState<number>(3);
  const [effortLevel, setEffortLevel] = useState<number>(2);

  const [models, setModels] = useState<ModelEntry[]>([]);
  const [evolution, setEvolution] = useState<{ production_model?: any; experiments: any[]; models: any[]; audit_events: any[] }>({ experiments: [], models: [], audit_events: [] });
  const [messages, setMessages] = useState<Message[]>([]);
  const [isGenerating, setIsGenerating] = useState(false);
  const [thinkingDetail, setThinkingDetail] = useState<string>('');

  const [voiceMode, setVoiceMode] = useState<'off' | 'push_to_talk' | 'continuous' | 'wake_word'>('off');
  const [micEnabled, setMicEnabled] = useState(false);
  const [voicePhase, setVoicePhase] = useState('idle');
  const [googleSession, setGoogleSession] = useState<{ signed_in: boolean; user: { email?: string; name?: string } | null }>({ signed_in: false, user: null });
  const [googleClientId, setGoogleClientId] = useState('');
  const [googleClientSecret, setGoogleClientSecret] = useState('');
  const [googleAuthPending, setGoogleAuthPending] = useState<{ auth_url: string; redirect_uri: string } | null>(null);

  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);

  const showNotice = useCallback((msg: string) => {
    setNotice(msg);
    window.setTimeout(() => setNotice((cur) => (cur === msg ? null : cur)), 4200);
  }, []);

  const sendWs = useCallback((type: string, payload: Record<string, unknown> = {}) => {
    const ws = socketRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify({ type, payload }));
    return true;
  }, []);

  const refreshAll = useCallback(() => {
    sendWs('get_cognitive_topology');
    sendWs('get_telemetry');
    sendWs('get_tasks');
    sendWs('get_integrations');
    sendWs('get_intelligence_feed');
    sendWs('get_notifications');
    sendWs('get_memory_stats');
    sendWs('get_models');
    sendWs('get_evolution_status');
    sendWs('get_google_session');
    sendWs('get_settings');
  }, [sendWs]);

  // Refresh relevant subsystem whenever user navigates to a tab
  useEffect(() => {
    if (wsState !== 'connected') return;
    if (tab === 'overview') {
      sendWs('get_cognitive_topology');
      sendWs('get_telemetry');
      sendWs('get_tasks');
    } else if (tab === 'tasks') {
      sendWs('get_tasks');
    } else if (tab === 'activity') {
      sendWs('get_cognitive_topology');
      sendWs('get_activity');
    } else if (tab === 'integrations') {
      sendWs('get_integrations');
    } else if (tab === 'devices') {
      sendWs('list_devices');
      sendWs('get_network_status');
    } else if (tab === 'intelligence') {
      sendWs('get_notifications');
      sendWs('get_intelligence_feed');
    } else if (tab === 'models') {
      sendWs('get_models');
    } else if (tab === 'evolution') {
      sendWs('get_evolution_status');
    } else if (tab === 'memory') {
      sendWs('get_memory_stats');
    } else if (tab === 'settings') {
      sendWs('get_autonomy_mode');
      sendWs('get_microphone_status');
      sendWs('get_google_session');
      sendWs('get_settings');
    }
  }, [tab, wsState, sendWs]);

  useEffect(() => {
    let cancelled = false;

    const connect = async () => {
      if (cancelled) return;
      setWsState('connecting');
      try {
        const ws = new WebSocket(`ws://${window.location.hostname || '127.0.0.1'}:8899`);
        socketRef.current = ws;

        ws.onmessage = async (ev) => {
          let parsed: { type: string; payload: any };
          try {
            parsed = JSON.parse(ev.data);
          } catch {
            return;
          }
          const { type, payload } = parsed;

          if (type === 'auth_challenge' && payload?.challenge) {
            try {
              const res = await fetch(`http://${window.location.hostname || '127.0.0.1'}:3001/api/auth-token`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ challenge: payload.challenge }),
              });
              const data = await res.json();
              ws.send(JSON.stringify({ type: 'auth_response', payload: { token: data.token } }));
            } catch {
              showNotice('Auth bridge unreachable on port 3001');
              ws.close();
            }
            return;
          }
          if (type === 'auth_failed') {
            showNotice(`Authentication failed: ${payload?.reason || 'unknown'}`);
            return;
          }

          if (type === 'session_ready') {
            setWsState('connected');
            const newSid = payload?.session?.id;
            const savedSid = window.sessionStorage.getItem('sam_session_id');
            if (savedSid && newSid && savedSid !== newSid && !(ws as any).__resumeTried) {
              (ws as any).__resumeTried = true;
              ws.send(JSON.stringify({ type: 'resume_session', payload: { session_id: savedSid } }));
              return;
            }
            if (newSid) {
              window.sessionStorage.setItem('sam_session_id', String(newSid));
            }
            const hist = Array.isArray(payload?.history) ? payload.history : [];
            setMessages(hist);
            const stillThinking = hist.some((m: any) => m?.status === 'thinking');
            setIsGenerating(stillThinking);
            if (!stillThinking) setThinkingDetail('');
            if (payload?.voice?.mode) setVoiceMode(payload.voice.mode);
            if (payload?.voice?.phase) setVoicePhase(payload.voice.phase);
            refreshAll();
          } else if (type === 'cognitive_topology') {
            setTopology(payload);
            if (Array.isArray(payload?.activity)) setActivities(payload.activity);
          } else if (type === 'telemetry') {
            setTelemetry((prev) => ({
              ...prev,
              ...payload,
              resident_model: cleanModelName(payload?.resident_model || prev.resident_model),
            }));
          } else if (type === 'tasks') {
            setTasks(payload?.tasks || []);
          } else if (type === 'shared_context') {
            const turns = Array.isArray(payload?.turns) ? payload.turns : [];
            setMessages((current) => {
              const byId = new Map(current.map((message) => [String(message.id), message]));
              for (const turn of turns) {
                const id = String(turn.id || `shared-${turn.created_at || Date.now()}`);
                byId.set(id, {
                  id,
                  role: turn.role === 'assistant' ? 'assistant' : 'user',
                  content: String(turn.content || turn.text || ''),
                  status: 'complete',
                  created_at: Number(turn.created_at || Date.now() / 1000),
                });
              }
              return Array.from(byId.values()).sort((a, b) => Number(a.created_at || 0) - Number(b.created_at || 0));
            });
            showNotice(`Chat context synchronized (${turns.length} local turns)`);
          } else if (type === 'devices_list') {
            setPairedDevices(payload?.devices || []);
          } else if (type === 'pairing_session' || type === 'pairing_status') {
            setPairingSession(payload || null);
          } else if (type === 'network_status') {
            setNetworkStatus(payload || null);
          } else if (type === 'device_event' && payload?.event_type === 'screen_frame' && payload?.frame_b64) {
            setMobileScreenFrame({
              deviceId: String(payload.device_id || ''),
              frameB64: String(payload.frame_b64),
              timestamp: Number(payload.timestamp || Date.now() / 1000),
            });
          } else if (type === 'mobile_control_result') {
            showNotice(
              payload?.ok
                ? `Phone control completed: ${payload?.action || 'action'}`
                : `Phone control blocked: ${payload?.error || 'permission required'}`,
            );
          } else if (type === 'notice' && (payload?.activity === 'pairing_requested' || payload?.activity === 'pairing_completed')) {
            if (payload?.pairing) setPairingSession(payload.pairing);
            if (payload?.activity === 'pairing_completed') sendWs('list_devices');
          } else if (type === 'integrations') {
            setProviders(payload?.providers || []);
          } else if (type === 'oauth_started') {
            setOauthPending(payload);
          } else if (type === 'integration_updated') {
            setOauthPending(null);
          } else if (type === 'gmail_search_results') {
            setGmailSearchResults(payload?.messages || []);
            setGmailThread(null);
          } else if (type === 'gmail_thread') {
            setGmailThread(payload || null);
          } else if (type === 'settings_state') {
            if (typeof payload?.proactivity_level === 'number') setProactivityLevel(payload.proactivity_level);
            if (typeof payload?.effort_level === 'number') setEffortLevel(payload.effort_level);
          } else if (type === 'proactive_policy_updated') {
            if (typeof payload?.proactivity_level === 'number') {
              setProactivityLevel(payload.proactivity_level);
              showNotice(`Proactivity set to ${payload.proactivity_label || payload.proactivity_level}`);
            }
          } else if (type === 'effort_level_updated') {
            if (typeof payload?.effort_level === 'number') {
              setEffortLevel(payload.effort_level);
              showNotice(`Effort set to ${payload.effort_label || payload.effort_level}`);
            }
          } else if (type === 'google_session') {
            setGoogleSession(payload);
            setGoogleAuthPending(null);
          } else if (type === 'google_signin_started') {
            setGoogleAuthPending(payload);
          } else if (type === 'intelligence_feed') {
            setFeed(payload?.items || []);
          } else if (type === 'intelligence_event') {
            setFeed((prev) => [payload, ...prev.filter((i) => i.id !== payload.id)].slice(0, 40));
          } else if (type === 'notifications') {
            setNotifications(payload?.items || []);
            setUnreadNotifs(payload?.unread_count ?? 0);
          } else if (type === 'notification') {
            setNotifications((prev) => [payload, ...prev.filter((n) => n.id !== payload.id)].slice(0, 50));
            setUnreadNotifs((u) => u + 1);
            showNotice(`${payload.title}: ${payload.message}`);
          } else if (type === 'activity') {
            const act: ActivityEntry = {
              id: `act-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              timestamp: payload?.timestamp || Date.now() / 1000,
              category: payload?.category || 'active',
              module: payload?.module || 'runtime',
              action: payload?.action || payload?.event || payload?.tool || 'Operation',
              status: payload?.status || 'processing',
              integration: payload?.integration,
              duration_ms: payload?.duration_ms,
              error: payload?.error,
            };
            setActivities((prev) => [act, ...prev].slice(0, 120));
            sendWs('get_cognitive_topology');
          } else if (type === 'activity_log') {
            if (Array.isArray(payload?.logs)) {
              setActivities(payload.logs);
            }
          } else if (type === 'memory_stats') {
            setMemoryStats(payload);
          } else if (type === 'models') {
            setModels(payload?.models || []);
          } else if (type === 'evolution_status') {
            setEvolution({ production_model: payload?.production_model, experiments: payload?.experiments || [], models: payload?.models || [], audit_events: payload?.audit_events || [] });
          } else if (type === 'chat_model_switched') {
            const modelName = cleanModelName(payload?.model_id || payload?.model || '');
            if (modelName) {
              setTelemetry((t) => ({ ...t, resident_model: modelName }));
              showNotice(`Switched local model to ${modelName}`);
            }
            sendWs('get_models');
          } else if (type === 'autonomy_mode' && payload?.mode) {
            setTelemetry((t) => ({ ...t, autonomy_mode: payload.mode }));
          } else if (type === 'message_created' && payload?.message) {
            setMessages((prev) => (prev.some((m) => m.id === payload.message.id) ? prev : [...prev, payload.message]));
            if (payload.message.status === 'thinking') setIsGenerating(true);
          } else if (type === 'message_updated' && payload?.message) {
            const updated: Message = payload.message;
            setMessages((prev) =>
              prev.some((m) => m.id === updated.id)
                ? prev.map((m) => (m.id === updated.id ? updated : m))
                : [...prev, updated]
            );
            if (updated.status === 'complete' || updated.status === 'error') {
              setIsGenerating(false);
              if (updated.content?.includes('Memory consolidated')) {
                setMemoryNote('Memory consolidation completed.');
              }
            }
          } else if (type === 'thought_started') {
            if (payload?.message?.id) {
              setMessages((prev) => (prev.some((m) => m.id === payload.message.id) ? prev : [...prev, payload.message]));
            }
            setIsGenerating(true);
            setThinkingDetail('Reasoning…');
            sendWs('get_cognitive_topology');
          } else if (type === 'thought_progress') {
            const detail = payload?.step?.detail || payload?.step?.phase || payload?.type;
            if (detail) setThinkingDetail(String(detail));
          } else if (type === 'thought_complete' || type === 'thought_failed') {
            if (payload?.message?.id) {
              const finalMsg: Message = payload.message;
              setMessages((prev) =>
                prev.some((m) => m.id === finalMsg.id)
                  ? prev.map((m) => (m.id === finalMsg.id ? finalMsg : m))
                  : [...prev, finalMsg]
              );
            }
            setIsGenerating(false);
            setThinkingDetail('');
            sendWs('get_cognitive_topology');
            sendWs('get_tasks');
          } else if (type === 'voice_state_changed' || type === 'voice_mode_changed') {
            const nextMode = payload?.voice?.mode ?? payload?.mode;
            const nextPhase = payload?.voice?.phase ?? payload?.phase;
            if (nextMode) setVoiceMode(nextMode);
            if (nextPhase) setVoicePhase(nextPhase);
          } else if (type === 'microphone_status') {
            setMicEnabled(Boolean(payload?.enabled));
          } else if (type === 'voice_audio' && (payload?.audio || payload?.audio_b64)) {
            try {
              const audioB64 = payload.audio || payload.audio_b64;
              const mimeType = payload.mimeType || payload.mime || 'audio/wav';
              const audio = new Audio(`data:${mimeType};base64,${audioB64}`);
              audio.play().catch(() => {});
            } catch {}
          } else if (type === 'notice') {
            if (payload?.approval_required) {
              setPendingApproval({
                title: String(payload.title || 'Permission required'),
                detail: String(payload.detail || ''),
                risk: payload.risk ? String(payload.risk) : undefined,
              });
            }
            if (payload?.summary || payload?.notice) {
              showNotice(String(payload.summary || payload.notice));
            }
          } else if (type === 'error') {
            if (payload?.code === 'not_found' && String(payload?.detail || '').includes('session')) {
              window.sessionStorage.removeItem('sam_session_id');
            }
            setIsGenerating(false);
            showNotice(payload?.detail || 'Backend error');
          }
        };

        ws.onclose = () => {
          setWsState('disconnected');
          if (!cancelled) reconnectTimerRef.current = window.setTimeout(connect, 2500);
        };
      } catch {
        setWsState('disconnected');
        if (!cancelled) reconnectTimerRef.current = window.setTimeout(connect, 3000);
      }
    };

    connect();
    const poll = window.setInterval(() => {
      if (socketRef.current?.readyState === WebSocket.OPEN) {
        sendWs('get_telemetry');
        sendWs('get_cognitive_topology');
      }
    }, 3500);

    return () => {
      cancelled = true;
      window.clearInterval(poll);
      if (reconnectTimerRef.current) window.clearTimeout(reconnectTimerRef.current);
      socketRef.current?.close();
    };
  }, [refreshAll, sendWs, showNotice]);

  const activeTasks = useMemo(
    () => tasks.filter((t) => !['COMPLETED', 'PARTIALLY_COMPLETED', 'FAILED', 'CANCELLED', 'VERIFICATION_FAILED', 'INTERRUPTED'].includes(t.status)),
    [tasks]
  );
  const executingTasks = useMemo(
    () => activeTasks.filter((t) => t.status === 'EXECUTING' || t.status === 'REPLANNING'),
    [activeTasks]
  );
  const awaitingApprovalTasks = useMemo(
    () => tasks.filter((t) => t.status === 'AWAITING_APPROVAL'),
    [tasks]
  );
  const connectedProviders = useMemo(() => providers.filter((p) => p.connected), [providers]);
  const errorNodes = useMemo(
    () => topology.nodes.filter((n) => n.status === 'error' || n.status === 'interrupted'),
    [topology.nodes]
  );

  const [connectionsSubTab, setConnectionsSubTab] = useState<'integrations' | 'devices'>('integrations');
  const [diagnosticsSubTab, setDiagnosticsSubTab] = useState<'mind' | 'models' | 'activity' | 'evolution'>('mind');

  const navItems: { id: CommandTab; label: string; icon: React.ReactNode; count?: number }[] = [
    { id: 'overview', label: 'Home', icon: <Cpu size={16} />, count: unreadNotifs || undefined },
    { id: 'tasks', label: 'Tasks', icon: <ListChecks size={16} />, count: activeTasks.length || undefined },
    { id: 'memory', label: 'Memory', icon: <Database size={16} /> },
    { id: 'connections', label: 'Connections', icon: <Plug size={16} />, count: (connectedProviders.length + pairedDevices.filter((d) => d.connected && !d.revoked).length) || undefined },
    { id: 'settings', label: 'Settings', icon: <Settings size={16} /> },
    { id: 'diagnostics', label: 'Diagnostics', icon: <Activity size={16} /> },
  ];

  const handleCommandSend = (text: string, attachment?: { name: string; mime: string; data_b64: string } | null) => {
    const ok = text.startsWith('/')
      ? sendWs('run_command', { command: text })
      : sendWs('send_message', { text, ...(attachment ? { file: attachment } : {}) });
    if (!ok) {
      showNotice('Not connected to SAM backend — reconnecting...');
    }
  };

  const operationalStateLabel = wsState === 'disconnected'
    ? 'Reconnecting…'
    : telemetry.emergency_stopped
    ? 'Paused'
    : awaitingApprovalTasks.length > 0
    ? `Needs Approval (${awaitingApprovalTasks.length})`
    : isGenerating
    ? 'Thinking…'
    : executingTasks.length > 0
    ? `Working on ${executingTasks.length} task${executingTasks.length === 1 ? '' : 's'}`
    : errorNodes.length > 0
    ? `Attention (${errorNodes[0].label})`
    : 'Ready';

  const operationalStateTone = telemetry.emergency_stopped || errorNodes.length > 0
    ? 'error'
    : awaitingApprovalTasks.length > 0
    ? 'waiting'
    : isGenerating || executingTasks.length > 0
    ? 'processing'
    : 'completed';

  return (
    <div className="os-root">
      {!bootDone && (
        <BootSequence
          wsState={wsState}
          residentModel={telemetry.resident_model}
          onComplete={() => setBootDone(true)}
        />
      )}
      {/* Top Bar */}
      <header className="os-menubar">
        <div className="os-brand">
          <span className={`os-dot ${wsState}`} />
          <span className="os-wordmark">SAM</span>
          <span className={`os-badge st-${operationalStateTone}`}>{operationalStateLabel}</span>
        </div>

        <div className="os-status-right">
          {wsState === 'disconnected' && (
            <button
              type="button"
              className="cmd-btn"
              onClick={() => window.location.reload()}
            >
              Reconnect
            </button>
          )}
          <button type="button" className="icon-ghost" onClick={() => setTab('overview')} title="Updates & Alerts">
            <Bell size={16} />
            {unreadNotifs > 0 && <span className="os-notif-dot">{unreadNotifs}</span>}
          </button>
          <button
            type="button"
            className={`os-stop-pill ${telemetry.emergency_stopped ? 'resumed' : ''}`}
            onClick={() => sendWs(telemetry.emergency_stopped ? 'resume_operation' : 'emergency_stop')}
          >
            <ShieldAlert size={13} />
            <span>{telemetry.emergency_stopped ? 'Resume SAM' : 'Pause SAM'}</span>
          </button>
        </div>
      </header>

      {notice && (
        <div className="os-toast" role="status">
          <span>{notice}</span>
          <button type="button" onClick={() => setNotice(null)}>×</button>
        </div>
      )}

      {pendingApproval && (
        <div className="os-toast" role="alertdialog" aria-label={pendingApproval.title} style={{ top: notice ? '96px' : '56px', borderColor: 'rgba(245, 158, 11, 0.55)' }}>
          <span>
            <strong>{pendingApproval.title}:</strong> {pendingApproval.detail}
          </span>
          <div style={{ display: 'flex', gap: '8px', marginLeft: '12px' }}>
            <button
              type="button"
              className="cmd-btn primary"
              onClick={() => {
                setPendingApproval(null);
                sendWs('send_message', { text: 'YES' });
              }}
            >
              Approve
            </button>
            <button
              type="button"
              className="cmd-btn danger"
              onClick={() => {
                setPendingApproval(null);
                sendWs('send_message', { text: 'NO' });
              }}
            >
              Deny
            </button>
          </div>
        </div>
      )}

      {/* Main Desktop Environment: Left Rail + Content */}
      <div className="os-shell">
        <nav className="os-rail" aria-label="Primary Navigation">
          {navItems.map((n) => (
            <button
              key={n.id}
              type="button"
              className={`rail-item ${tab === n.id ? 'active' : ''}`}
              onClick={() => setTab(n.id)}
            >
              {n.icon}
              <span>{n.label}</span>
              {n.count !== undefined && <span className="rail-count">{n.count}</span>}
            </button>
          ))}
        </nav>

        <main className="os-stage">
          {tab === 'overview' && (
            <div className="home-workspace">
              <section className="home-companion-pane" aria-label="Companion overview">
                <div className="panel-shell" style={{ height: 'auto' }}>
                  <div className="panel-header" style={{ marginBottom: '12px' }}>
                    <div>
                      <h2>{operationalStateLabel}</h2>
                      <p>
                        {awaitingApprovalTasks.length > 0
                          ? `${awaitingApprovalTasks.length} action waiting for your approval.`
                          : executingTasks.length > 0
                          ? `Working on ${executingTasks[0].objective}.`
                          : 'SAM is running locally on your computer and ready to help.'}
                      </p>
                    </div>
                    <button type="button" className="cmd-btn" onClick={() => setTab('tasks')}>
                      View Tasks
                    </button>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '10px' }}>
                    <div className="stat-box">
                      <label>Active Tasks</label>
                      <strong>{activeTasks.length}</strong>
                    </div>
                    <div className="stat-box">
                      <label>Connected Services</label>
                      <strong>{connectedProviders.length}</strong>
                    </div>
                    <div className="stat-box">
                      <label>Unread Updates</label>
                      <strong>{unreadNotifs}</strong>
                    </div>
                  </div>
                </div>

                {awaitingApprovalTasks.length > 0 && (
                  <div className="panel-shell" style={{ height: 'auto' }}>
                    <div className="panel-header" style={{ marginBottom: '10px' }}>
                      <div>
                        <h2>Needs Your Attention</h2>
                        <p>Approve or deny pending actions before SAM proceeds.</p>
                      </div>
                    </div>
                    <div style={{ display: 'grid', gap: '8px' }}>
                      {awaitingApprovalTasks.map((t) => (
                        <div key={t.task_id} className="inspector-warn" style={{ justifyContent: 'space-between' }}>
                          <span>{t.objective}</span>
                          <div style={{ display: 'flex', gap: '6px' }}>
                            <button type="button" className="cmd-btn primary" onClick={() => sendWs('approve_task', { task_id: t.task_id })}>Approve</button>
                            <button type="button" className="cmd-btn danger" onClick={() => sendWs('deny_task', { task_id: t.task_id })}>Deny</button>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="panel-shell" style={{ flex: 1, minHeight: '220px' }}>
                  <NotificationsCenter
                    notifications={notifications}
                    feed={feed}
                    onMarkAllRead={() => sendWs('mark_notifications_read', {})}
                    onDismiss={(id) => sendWs('dismiss_notification', { notification_id: id })}
                    onRefresh={() => {
                      sendWs('get_notifications');
                      sendWs('get_intelligence_feed');
                    }}
                  />
                </div>
              </section>

              <section className="home-chat-pane" aria-label="Conversation">
                <CommandSurface
                  messages={messages}
                  isGenerating={isGenerating}
                  thinkingDetail={thinkingDetail}
                  micEnabled={micEnabled}
                  voicePhase={voicePhase}
                  onSend={handleCommandSend}
                  onStop={() => sendWs('cancel_generation')}
                  onToggleMic={() => sendWs('microphone_set_enabled', { enabled: !micEnabled })}
                  onPttStart={() => sendWs('voice_ptt_start')}
                  onPttStop={(audio) => sendWs('voice_ptt_stop', { audio })}
                  onRateMessage={(messageId, rating) => sendWs('rate_response', { message_id: messageId, rating })}
                  sideMode={true}
                />
              </section>
            </div>
          )}

          {tab === 'tasks' && (
            <div className="os-page">
              <TaskInspector
                tasks={tasks}
                onRefresh={() => sendWs('get_tasks')}
                onApprove={(id) => sendWs('approve_task', { task_id: id })}
                onDeny={(id) => sendWs('deny_task', { task_id: id })}
                onPause={(id) => sendWs('pause_task', { task_id: id })}
                onResume={(id) => sendWs('resume_task', { task_id: id })}
                onCancel={(id) => sendWs('cancel_task', { task_id: id })}
              />
            </div>
          )}

          {tab === 'connections' && (
            <div className="os-page">
              <div className="panel-shell">
                <div className="panel-header">
                  <div>
                    <h2>Connections</h2>
                    <p>Manage Google Workspace services and paired companion devices.</p>
                  </div>
                  <div className="task-controls">
                    <button
                      type="button"
                      className={`cmd-btn ${connectionsSubTab === 'integrations' ? 'primary' : ''}`}
                      onClick={() => setConnectionsSubTab('integrations')}
                    >
                      Services ({connectedProviders.length})
                    </button>
                    <button
                      type="button"
                      className={`cmd-btn ${connectionsSubTab === 'devices' ? 'primary' : ''}`}
                      onClick={() => setConnectionsSubTab('devices')}
                    >
                      Devices ({pairedDevices.length})
                    </button>
                  </div>
                </div>
                <div className="panel-body">
                  {connectionsSubTab === 'integrations' ? (
                    <IntegrationsCenter
                      providers={providers}
                      oauthPending={oauthPending}
                      onRefresh={() => sendWs('get_integrations')}
                      onConnect={(providerId, credentials, granted_scopes, sync_interval_seconds) =>
                        sendWs('connect_integration', { provider_id: providerId, credentials, granted_scopes, sync_interval_seconds })
                      }
                      onStartOAuth={(providerId, config, granted_scopes, sync_interval_seconds) =>
                        sendWs('start_oauth_integration', { provider_id: providerId, config, granted_scopes, sync_interval_seconds, open_browser: true })
                      }
                      onDisconnect={(providerId) => sendWs('disconnect_integration', { provider_id: providerId })}
                      onUpdateScopes={(providerId, granted_scopes) =>
                        sendWs('update_integration_scopes', { provider_id: providerId, granted_scopes })
                      }
                      onConfigure={(providerId, enabled, sync_interval_seconds) =>
                        sendWs('configure_integration', { provider_id: providerId, enabled, sync_interval_seconds })
                      }
                      onSync={(providerId) => sendWs('sync_integration', { provider_id: providerId })}
                      gmailSearchResults={gmailSearchResults}
                      gmailThread={gmailThread}
                      onSearchGmail={(query) => sendWs('search_gmail', { query, max_results: 20 })}
                      onReadGmailThread={(threadId) => sendWs('read_gmail_thread', { thread_id: threadId })}
                    />
                  ) : (
                    <DeviceConnections
                      devices={pairedDevices}
                      pairing={pairingSession}
                      networkStatus={networkStatus}
                      mobileScreenFrame={mobileScreenFrame}
                      onCreatePairing={() => sendWs('create_pairing_session', {})}
                      onApprovePairing={(pairingId) => sendWs('pair_approve', { pairing_id: pairingId })}
                      onRejectPairing={(pairingId) => sendWs('pair_reject', { pairing_id: pairingId })}
                      onRevokeDevice={(deviceId) => sendWs('revoke_device', { device_id: deviceId })}
                      onMobileControl={(deviceId, action) => sendWs('mobile_control', { device_id: deviceId, action })}
                      onSyncChat={() => sendWs('get_shared_context', { limit: 100 })}
                      onRefresh={() => {
                        sendWs('list_devices');
                        sendWs('get_network_status');
                      }}
                    />
                  )}
                </div>
              </div>
            </div>
          )}

          {tab === 'diagnostics' && (
            <div className="os-page">
              <div className="panel-shell">
                <div className="panel-header">
                  <div>
                    <h2>System Diagnostics</h2>
                    <p>
                      Model: <strong>{telemetry.resident_model}</strong> · CPU {telemetry.cpu_percent}% · VRAM {(telemetry.vram_used / 1024).toFixed(1)}/{(telemetry.vram_total / 1024).toFixed(1)} GB · Autonomy: {telemetry.autonomy_mode.toUpperCase()}
                    </p>
                  </div>
                  <div className="task-controls">
                    <button type="button" className={`cmd-btn ${diagnosticsSubTab === 'mind' ? 'primary' : ''}`} onClick={() => setDiagnosticsSubTab('mind')}>Live Mind</button>
                    <button type="button" className={`cmd-btn ${diagnosticsSubTab === 'models' ? 'primary' : ''}`} onClick={() => { setDiagnosticsSubTab('models'); sendWs('get_models'); }}>Models</button>
                    <button type="button" className={`cmd-btn ${diagnosticsSubTab === 'activity' ? 'primary' : ''}`} onClick={() => { setDiagnosticsSubTab('activity'); sendWs('get_activity'); }}>Activity Log</button>
                    <button type="button" className={`cmd-btn ${diagnosticsSubTab === 'evolution' ? 'primary' : ''}`} onClick={() => { setDiagnosticsSubTab('evolution'); sendWs('get_evolution_status'); }}>Evolution</button>
                  </div>
                </div>
                <div className="panel-body">
                  {diagnosticsSubTab === 'mind' && (
                    <div style={{ height: '480px', position: 'relative' }}>
                      <SpatialNeuralCore
                        nodes={topology.nodes}
                        edges={topology.edges}
                        pulses={topology.pulses}
                        selectedNodeId={selectedNodeId}
                        onSelectNode={setSelectedNodeId}
                      />
                    </div>
                  )}
                  {diagnosticsSubTab === 'models' && (
                    <div className="model-grid">
                      {models.length === 0 ? (
                        <div className="empty-state">No local models reported yet. Click Models to refresh.</div>
                      ) : models.map((m) => {
                        const clean = cleanModelName(m.id);
                        const active = clean === cleanModelName(telemetry.resident_model);
                        return (
                          <div key={m.id} className={`model-card ${active ? 'active' : ''}`}>
                            <div className="task-item-top">
                              <strong>{m.display_name || clean}</strong>
                              {active && <span className="os-badge st-completed">Active</span>}
                              {(m as any).exceeds_vram && (
                                <span className="os-badge st-waiting" title={(m as any).vram_note}>&gt;6GB VRAM</span>
                              )}
                            </div>
                            <div className="mono-meta">{m.id}{m.size_gb ? ` · ${m.size_gb} GB` : ''}</div>
                            <div className="task-controls">
                              <button
                                type="button"
                                className={`cmd-btn ${active ? '' : 'primary'}`}
                                onClick={() => sendWs('switch_chat_model', { model_id: m.id })}
                              >
                                {active ? 'Resident' : 'Activate'}
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                  {diagnosticsSubTab === 'activity' && (
                    <ActivityStream
                      activities={activities}
                      onRefresh={() => {
                        sendWs('get_cognitive_topology');
                        sendWs('get_activity');
                      }}
                    />
                  )}
                  {diagnosticsSubTab === 'evolution' && (
                    <div>
                      <p className="mono-meta">Production: {evolution.production_model?.id || 'No governed production candidate'}</p>
                      <h3>Experiments</h3>
                      <div className="model-grid">{evolution.experiments.map((e) => <div className="model-card" key={e.id}><strong>{e.name}</strong><div className="mono-meta">{e.state} · {e.base_model_id}</div>{e.failure_reason && <p>{e.failure_reason}</p>}</div>)}</div>
                      {!evolution.experiments.length && <p className="mono-meta">No experiments have been created.</p>}
                      <h3>Recent governance events</h3>
                      {evolution.audit_events.length === 0 ? (
                        <p className="mono-meta">No governance events recorded.</p>
                      ) : (
                        <div className="mono-meta">{evolution.audit_events.slice(0, 10).map((e) => <div key={e.id}>{e.created_at} · {e.event_type} · {e.subject_id}</div>)}</div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {tab === 'memory' && (
            <div className="os-page">
              <div className="panel-shell">
                <div className="panel-header">
                  <div>
                    <h2>Memory & Knowledge Graph</h2>
                    <p>Working focus: {memoryStats.working_focus}</p>
                  </div>
                  <div className="task-controls">
                    <button
                      type="button"
                      className="cmd-btn"
                      onClick={() => sendWs('clear_memory_working')}
                    >
                      Clear Working Focus
                    </button>
                    <button
                      type="button"
                      className="cmd-btn primary"
                      onClick={() => {
                        setMemoryNote('Consolidating memory…');
                        sendWs('run_command', { command: '/consolidate' });
                      }}
                    >
                      <Sparkles size={14} /> Consolidate
                    </button>
                  </div>
                </div>
                {memoryNote && <div className="fi-surface" style={{ marginBottom: 14 }}>{memoryNote}</div>}
                <div className="stat-grid">
                  <div className="stat-box"><label>Scratchpad</label><strong>{memoryStats.scratchpad_slots}</strong></div>
                  <div className="stat-box"><label>Episodic Traces</label><strong>{memoryStats.episodic_traces}</strong></div>
                  <div className="stat-box"><label>Semantic Facts</label><strong>{memoryStats.semantic_facts}</strong></div>
                  <div className="stat-box"><label>KG Nodes</label><strong>{memoryStats.kg_nodes}</strong></div>
                  <div className="stat-box"><label>KG Edges</label><strong>{memoryStats.kg_edges}</strong></div>
                </div>
              </div>
            </div>
          )}

          {tab === 'settings' && (
            <div className="os-page">
              <div className="panel-shell">
                <div className="panel-header">
                  <div>
                    <h2>Settings</h2>
                    <p>Configure execution boundaries, proactivity, voice mode, and local-first privacy.</p>
                  </div>
                </div>
                <div className="panel-body">
                <div className="fi-section">
                  <label>Execution Autonomy</label>
                  <div className="task-controls">
                    {(['review', 'auto', 'turbo'] as const).map((mode) => (
                      <button
                        key={mode}
                        type="button"
                        className={`cmd-btn ${telemetry.autonomy_mode === mode ? 'primary' : ''}`}
                        onClick={() => sendWs('set_autonomy_mode', { mode })}
                      >
                        {mode.toUpperCase()}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="fi-section" style={{ marginTop: 18 }}>
                  <div className="sam-slider-header">
                    <label htmlFor="sam-proactivity-slider">Proactivity Level</label>
                    <span className="sam-slider-badge">
                      {proactivityLevel} · {PROACTIVITY_LEVELS[proactivityLevel]?.label || 'Proactive'}
                    </span>
                  </div>
                  <div className="fi-surface sam-slider-box">
                    <input
                      id="sam-proactivity-slider"
                      className="sam-range"
                      type="range"
                      min={1}
                      max={5}
                      step={1}
                      value={proactivityLevel}
                      onChange={(e) => {
                        const lvl = Number(e.target.value);
                        setProactivityLevel(lvl);
                        sendWs('set_proactive_policy', { proactivity_level: lvl });
                      }}
                    />
                    <div className="sam-slider-ticks">
                      {[1, 2, 3, 4, 5].map((n) => (
                        <span key={n} className={proactivityLevel === n ? 'active' : ''}>
                          {PROACTIVITY_LEVELS[n].label}
                        </span>
                      ))}
                    </div>
                    <p className="sam-slider-desc">{PROACTIVITY_LEVELS[proactivityLevel]?.desc}</p>
                  </div>
                </div>
                <div className="fi-section" style={{ marginTop: 18 }}>
                  <div className="sam-slider-header">
                    <label htmlFor="sam-effort-slider">Effort Level</label>
                    <span className="sam-slider-badge">
                      {effortLevel} · {EFFORT_LEVELS[effortLevel]?.label || 'Balanced'}
                    </span>
                  </div>
                  <div className="fi-surface sam-slider-box">
                    <input
                      id="sam-effort-slider"
                      className="sam-range"
                      type="range"
                      min={1}
                      max={5}
                      step={1}
                      value={effortLevel}
                      onChange={(e) => {
                        const lvl = Number(e.target.value);
                        setEffortLevel(lvl);
                        sendWs('set_effort_level', { level: lvl });
                      }}
                    />
                    <div className="sam-slider-ticks">
                      {[1, 2, 3, 4, 5].map((n) => (
                        <span key={n} className={effortLevel === n ? 'active' : ''}>
                          {EFFORT_LEVELS[n].label}
                        </span>
                      ))}
                    </div>
                    <p className="sam-slider-desc">{EFFORT_LEVELS[effortLevel]?.desc}</p>
                  </div>
                </div>
                <div className="fi-section" style={{ marginTop: 18 }}>
                  <label>Voice Pipeline Mode</label>
                  <div className="task-controls">
                    {(['off', 'push_to_talk', 'continuous', 'wake_word'] as const).map((vm) => (
                      <button
                        key={vm}
                        type="button"
                        className={`cmd-btn ${voiceMode === vm ? 'primary' : ''}`}
                        onClick={() => sendWs('voice_set_mode', { mode: vm })}
                      >
                        <Volume2 size={13} /> {vm.replace(/_/g, ' ')}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="fi-section" style={{ marginTop: 18 }}>
                  <label>Google Account (Unified Sign-In &amp; Workspace)</label>
                  {googleSession.signed_in && googleSession.user ? (
                    <div className="fi-surface" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span>Signed in as <strong>{googleSession.user.name || googleSession.user.email}</strong> ({googleSession.user.email})</span>
                      <button type="button" className="cmd-btn danger" onClick={() => sendWs('logout_google')}>Sign Out</button>
                    </div>
                  ) : (
                    <div className="auth-form">
                      <div className="auth-note">
                        <span>
                          Use a <strong>Desktop app</strong> OAuth Client ID, or add{' '}
                          <code>http://127.0.0.1:8765/oauth/callback</code> to Authorized Redirect URIs in Google Cloud Console.
                        </span>
                      </div>
                      <div className="form-field">
                        <input
                          type="text"
                          placeholder="Google OAuth2 Client ID (123...apps.googleusercontent.com)"
                          value={googleClientId}
                          onChange={(e) => setGoogleClientId(e.target.value)}
                        />
                      </div>
                      <div className="form-field">
                        <input
                          type="password"
                          placeholder="Client Secret (required for Web App clients, optional for Desktop)"
                          value={googleClientSecret}
                          onChange={(e) => setGoogleClientSecret(e.target.value)}
                        />
                      </div>
                      <div className="task-controls">
                        <button
                          type="button"
                          className="cmd-btn primary"
                          onClick={() => sendWs('start_google_signin', { client_id: googleClientId.trim(), client_secret: googleClientSecret.trim(), open_browser: true })}
                        >
                          Continue with Google
                        </button>
                      </div>
                      {googleAuthPending && (
                        <div className="inspector-warn">
                          <span>
                            Waiting for Google Sign-In callback on <code>{googleAuthPending.redirect_uri}</code>.{' '}
                            <a href={googleAuthPending.auth_url} target="_blank" rel="noreferrer" style={{ color: '#7dd3fc' }}>
                              Open Google Sign-In
                            </a>
                          </span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
                <div className="fi-section" style={{ marginTop: 18 }}>
                  <label><HardDrive size={12} /> Local-First Architecture</label>
                  <div className="fi-surface">
                    Inference runs locally via Ollama ({telemetry.resident_model}). External services require explicit authorization and encrypt tokens using Windows DPAPI.
                  </div>
                </div>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>

      {/* Floating Command Surface on secondary tabs */}
      {tab !== 'overview' && (
        <CommandSurface
          messages={messages}
          isGenerating={isGenerating}
          thinkingDetail={thinkingDetail}
          micEnabled={micEnabled}
          voicePhase={voicePhase}
          onSend={handleCommandSend}
          onStop={() => sendWs('cancel_generation')}
          onToggleMic={() => sendWs('microphone_set_enabled', { enabled: !micEnabled })}
          onPttStart={() => sendWs('voice_ptt_start')}
          onPttStop={(audio) => sendWs('voice_ptt_stop', { audio })}
          onRateMessage={(messageId, rating) => sendWs('rate_response', { message_id: messageId, rating })}
          sideMode={false}
        />
      )}
    </div>
  );
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <SamErrorBoundary>
      <SamOS />
    </SamErrorBoundary>
  </React.StrictMode>
);
