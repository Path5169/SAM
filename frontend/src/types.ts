export type NodeStatus = 'idle' | 'processing' | 'waiting' | 'completed' | 'error' | 'interrupted';

export type OperationalState =
  | 'IDLE'
  | 'OBSERVING'
  | 'THINKING'
  | 'PLANNING'
  | 'WORKING'
  | 'WAITING_FOR_APPROVAL'
  | 'VERIFYING'
  | 'BLOCKED'
  | 'RECOVERING'
  | 'COMPLETED'
  | 'PAUSED';

export interface CognitiveNode {
  id: string;
  label: string;
  role: string;
  purpose: string;
  group: 'core' | 'cognition' | 'io' | 'execution' | 'security' | 'integrations';
  x: number;
  y: number;
  status: NodeStatus;
  current_task: string;
  inputs: string[];
  outputs: string[];
  dependencies: string[];
  connected_to: string[];
  recent_activity: string[];
  error_count: number;
  last_error: string | null;
  avg_latency_ms: number;
  event_count: number;
  last_active_at: number | null;
}

export interface CognitiveEdge {
  id: string;
  source: string;
  target: string;
  label: string;
}

export interface EdgePulse {
  edge_id: string;
  timestamp: number;
  status: string;
}

export interface ActivityEntry {
  id: string;
  timestamp: number;
  category: 'active' | 'monitoring' | 'scheduled' | 'completed' | 'failed' | 'waiting_permission' | string;
  module: string;
  action: string;
  status: string;
  integration?: string | null;
  duration_ms?: number | null;
  error?: string | null;
}

export interface CognitiveTopology {
  nodes: CognitiveNode[];
  edges: CognitiveEdge[];
  pulses: EdgePulse[];
  activity: ActivityEntry[];
  operational_state?: OperationalState;
  operational_detail?: string;
  health?: {
    overall_status?: string;
    total_count?: number;
    healthy_count?: number;
    degraded_count?: number;
    unhealthy_count?: number;
  };
}

export interface ScopeSpec {
  id: string;
  label: string;
  description: string;
  required: boolean;
  sensitive: boolean;
}

export interface AuthFieldSpec {
  key: string;
  label: string;
  secret: boolean;
  required: boolean;
  placeholder: string;
  default: string;
}

export interface IntegrationProvider {
  id: string;
  name: string;
  category: string;
  description: string;
  auth_type: string;
  auth_instructions: string;
  rate_limit_seconds: number;
  requested_scopes: ScopeSpec[];
  auth_fields: AuthFieldSpec[];
  vault_backend: string;
  has_credentials: boolean;
  enabled: boolean;
  connected: boolean;
  status: 'disconnected' | 'connected' | 'syncing' | 'error' | 'reauth_required';
  granted_scopes: string[];
  sync_interval_seconds: number;
  last_sync_at: number | null;
  last_error: string | null;
  account_label: string;
  items_count: number;
  accessible_data_summary: string;
  quick_presets?: { label: string; fields: Record<string, string> }[];
  saved_oauth_client_id?: string;
}

export interface GmailMessageSummary {
  id: string;
  thread_id: string;
  subject: string;
  from: string;
  date: string;
  snippet: string;
}

export interface GmailThreadSummary {
  id: string;
  messages: GmailMessageSummary[];
}

export interface IntelligenceItem {
  id: string;
  provider_id: string;
  category: string;
  title: string;
  summary: string;
  sender: string;
  timestamp: number;
  priority: 'low' | 'normal' | 'high' | 'urgent';
  actionable: boolean;
  deadline?: string | null;
  raw_preview?: string;
}

export interface NotificationItem {
  id: string;
  title: string;
  message: string;
  why: string;
  source: string;
  category: string;
  priority: 'low' | 'normal' | 'high' | 'urgent';
  created_at: number;
  read: boolean;
  dismissed: boolean;
}

export interface TaskStep {
  step_id?: string;
  description?: string;
  status?: string;
  action_type?: string;
  target?: string;
  module?: string;
}

export interface TaskRecord {
  task_id: string;
  objective: string;
  status: string;
  created_at?: number;
  updated_at?: number;
  error?: string | null;
  evidence?: string[];
  permissions?: string[];
  plan?: {
    steps?: TaskStep[];
    summary?: string;
  };
  metadata?: {
    pending_approval?: {
      tool?: string;
      reason?: string;
    };
  };
}

export interface TelemetryData {
  gpu_name: string;
  gpu_util: number;
  vram_total: number;
  vram_used: number;
  vram_free: number;
  ram_total: number;
  ram_used: number;
  cpu_percent: number;
  task_queue_depth: number;
  resident_model: string;
  emergency_stopped: boolean;
  autonomy_mode: 'review' | 'auto' | 'turbo';
}

export interface MemoryStats {
  working_focus: string;
  scratchpad_slots: number;
  episodic_traces: number;
  semantic_facts: number;
  kg_nodes: number;
  kg_edges: number;
}

export interface ModelEntry {
  id: string;
  display_name?: string;
  name?: string;
  provider?: string;
  installed?: boolean;
  enabled?: boolean;
  size_gb?: number;
  capabilities?: string[];
}

export interface MessageAttachment {
  type?: string;
  mime?: string;
  data_b64?: string;
  name?: string;
}

export interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  status?: 'thinking' | 'streaming' | 'complete' | 'error';
  created_at?: number;
  elapsed?: number;
  attachment?: { name: string };
  attachments?: MessageAttachment[];
}

export interface SessionSummary {
  id: string;
  title?: string;
  preview?: string;
  updated_at?: number;
  message_count?: number;
}

export type CommandTab =
  | 'overview'
  | 'tasks'
  | 'memory'
  | 'connections'
  | 'settings'
  | 'diagnostics'
  | 'activity'
  | 'devices'
  | 'integrations'
  | 'intelligence'
  | 'models'
  | 'evolution';
