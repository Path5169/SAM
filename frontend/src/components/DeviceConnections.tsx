import React, { useState } from 'react';
import { Smartphone, QrCode, ShieldCheck, ShieldOff, RefreshCw, Wifi, Globe } from 'lucide-react';
import { QRCodeSVG } from 'qrcode.react';

export interface PairedDevice {
  device_id: string;
  nickname: string;
  paired_at?: number | null;
  revoked: boolean;
  revoked_at?: number | null;
  last_seen_at?: number | null;
  last_transport?: string | null;
  connected: boolean;
}

export interface PairingSessionState {
  pairing_id: string;
  state: string;
  expires_at: number;
  expired?: boolean;
  device_name?: string | null;
  device_model?: string | null;
  remote_addr?: string | null;
  issued_device_id?: string | null;
  qr_payload?: Record<string, unknown>;
}

export interface NetworkStatusInfo {
  current_transport?: string;
  tailscale?: {
    installed?: boolean;
    online?: boolean;
    ip?: string | null;
    dns_name?: string | null;
    backend_state?: string;
  };
  endpoints?: {
    port?: number;
    tailscale_ip?: string | null;
    tailscale_dns?: string | null;
    lan_ips?: string[];
  };
}

interface Props {
  devices: PairedDevice[];
  pairing: PairingSessionState | null;
  networkStatus: NetworkStatusInfo | null;
  mobileScreenFrame?: { deviceId?: string; frameB64?: string; timestamp?: number } | null;
  onCreatePairing: () => void;
  onApprovePairing: (pairingId: string) => void;
  onRejectPairing: (pairingId: string) => void;
  onRevokeDevice: (deviceId: string) => void;
  onMobileControl?: (deviceId: string, action: string, params?: Record<string, unknown>) => void;
  onSyncChat?: () => void;
  onRefresh: () => void;
}

export const DeviceConnections: React.FC<Props> = ({
  devices,
  pairing,
  networkStatus,
  mobileScreenFrame,
  onCreatePairing,
  onApprovePairing,
  onRejectPairing,
  onRevokeDevice,
  onMobileControl,
  onSyncChat,
  onRefresh,
}) => {
  const [copied, setCopied] = useState(false);
  const [showRawPayload, setShowRawPayload] = useState(false);

  const qrJson = pairing?.qr_payload ? JSON.stringify(pairing.qr_payload) : '';
  const tsOnline = Boolean(networkStatus?.tailscale?.online);

  const handleCopy = () => {
    if (!qrJson) return;
    navigator.clipboard?.writeText(qrJson);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div style={{ display: 'grid', gap: '16px' }}>
      {/* Network & Tailscale Status */}
      <div className="detail-card" style={{ padding: '16px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Globe size={18} /> Connectivity Layer
          </h3>
          <button type="button" className="cmd-btn" onClick={onRefresh}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '12px' }}>
          <div>
            <div style={{ opacity: 0.7, fontSize: '12px' }}>Tailscale Private Network</div>
            <div style={{ fontWeight: 600 }}>
              {tsOnline
                ? `Online (${networkStatus?.tailscale?.ip || 'connected'})`
                : networkStatus?.tailscale?.installed
                  ? `Offline (${networkStatus?.tailscale?.backend_state || 'stopped'})`
                  : 'Not installed on host'}
            </div>
            {networkStatus?.tailscale?.dns_name && (
              <div style={{ fontSize: '12px', opacity: 0.75 }}>{networkStatus.tailscale.dns_name}</div>
            )}
          </div>
          <div>
            <div style={{ opacity: 0.7, fontSize: '12px' }}>Local Network (LAN)</div>
            <div style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: '6px' }}>
              <Wifi size={14} />
              {(networkStatus?.endpoints?.lan_ips || []).join(', ') || 'Loopback only'}
            </div>
          </div>
          <div>
            <div style={{ opacity: 0.7, fontSize: '12px' }}>WebSocket Port</div>
            <div style={{ fontWeight: 600 }}>:{networkStatus?.endpoints?.port ?? 8899}</div>
          </div>
        </div>
      </div>

      {/* QR Device Pairing */}
      <div className="detail-card" style={{ padding: '16px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
            <QrCode size={18} /> Pair SAM Mobile
          </h3>
          <button type="button" className="cmd-btn primary" onClick={onCreatePairing}>
            Generate Pairing Challenge
          </button>
        </div>

        {!pairing && (
          <p style={{ opacity: 0.75, margin: 0 }}>
            Generate a short-lived cryptographic pairing challenge to connect your Android phone. No permanent secrets are placed in the QR code, and explicit approval here is required.
          </p>
        )}

        {pairing && (
          <div style={{ display: 'grid', gap: '12px' }}>
            <div style={{ display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
              <span className="os-badge">State: {pairing.state}</span>
              <span style={{ fontSize: '12px', opacity: 0.75 }}>ID: {pairing.pairing_id}</span>
            </div>

            {pairing.state === 'awaiting_approval' && (
              <div style={{ padding: '12px', border: '1px solid rgba(255,190,60,0.5)', borderRadius: '8px' }}>
                <div style={{ fontWeight: 600, marginBottom: '6px' }}>
                  Device Detected: {pairing.device_name || 'Android Device'}
                  {pairing.device_model ? ` (${pairing.device_model})` : ''}
                </div>
                <div style={{ fontSize: '12px', opacity: 0.8, marginBottom: '10px' }}>
                  Remote IP: {pairing.remote_addr || 'unknown'} — Approve only if you initiated this scan on your phone.
                </div>
                <div style={{ display: 'flex', gap: '8px' }}>
                  <button
                    type="button"
                    className="cmd-btn primary"
                    onClick={() => onApprovePairing(pairing.pairing_id)}
                  >
                    <ShieldCheck size={14} /> Approve Device
                  </button>
                  <button
                    type="button"
                    className="cmd-btn danger"
                    onClick={() => onRejectPairing(pairing.pairing_id)}
                  >
                    <ShieldOff size={14} /> Reject
                  </button>
                </div>
              </div>
            )}

            {qrJson && pairing.state === 'waiting_for_scan' && (
              <div style={{ display: 'flex', gap: '16px', alignItems: 'flex-start', flexWrap: 'wrap' }}>
                <div style={{ background: '#ffffff', padding: '10px', borderRadius: '8px', display: 'inline-flex' }}>
                  <QRCodeSVG value={qrJson} size={144} />
                </div>
                <div style={{ flex: 1, minWidth: '220px' }}>
                  <div style={{ fontSize: '12px', opacity: 0.85, marginBottom: '8px' }}>
                    Scan this QR code in the SAM Mobile app (expires in ~2 minutes).
                  </div>
                  <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    <button type="button" className="cmd-btn" onClick={handleCopy}>
                      {copied ? 'Copied!' : 'Copy Payload'}
                    </button>
                    <button type="button" className="cmd-btn" onClick={() => setShowRawPayload((v) => !v)}>
                      {showRawPayload ? 'Hide Raw Payload' : 'Show Raw Payload'}
                    </button>
                  </div>
                  {showRawPayload && (
                    <pre style={{ fontSize: '11px', padding: '10px', background: 'rgba(0,0,0,0.35)', borderRadius: '6px', overflowX: 'auto', marginTop: '8px' }}>
                      {qrJson}
                    </pre>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Connected & Paired Devices */}
      <div className="detail-card" style={{ padding: '16px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Smartphone size={18} /> Paired Devices ({devices.length})
          </h3>
          {onSyncChat && devices.some((d) => d.connected && !d.revoked) && (
            <button type="button" className="cmd-btn" onClick={onSyncChat}>
              <RefreshCw size={14} /> Sync Mobile Chat
            </button>
          )}
        </div>
        {mobileScreenFrame?.frameB64 && (
          <div style={{ marginBottom: '12px', padding: '10px', borderRadius: '8px', background: 'rgba(0,0,0,0.28)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px', fontSize: '12px', opacity: 0.85 }}>
              <span>Live Mobile Screen ({mobileScreenFrame.deviceId || 'device'})</span>
              {onMobileControl && mobileScreenFrame.deviceId && (
                <button
                  type="button"
                  className="cmd-btn"
                  onClick={() => onMobileControl(mobileScreenFrame.deviceId!, 'home')}
                >
                  Home
                </button>
              )}
            </div>
            <img
              src={`data:image/jpeg;base64,${mobileScreenFrame.frameB64}`}
              alt="Mobile screen frame"
              style={{ maxWidth: '100%', maxHeight: '240px', borderRadius: '6px' }}
            />
          </div>
        )}
        {devices.length === 0 ? (
          <p style={{ opacity: 0.75, margin: 0 }}>No mobile devices paired yet.</p>
        ) : (
          <div style={{ display: 'grid', gap: '8px' }}>
            {devices.map((d) => (
              <div
                key={d.device_id}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '10px 12px',
                  borderRadius: '8px',
                  background: 'rgba(255,255,255,0.03)',
                }}
              >
                <div>
                  <div style={{ fontWeight: 600 }}>
                    {d.nickname}{' '}
                    <span style={{ fontSize: '12px', opacity: 0.8 }}>
                      [{d.revoked ? 'REVOKED' : d.connected ? `CONNECTED (${d.last_transport || 'ws'})` : 'OFFLINE'}]
                    </span>
                  </div>
                  <div style={{ fontSize: '11px', opacity: 0.65 }}>ID: {d.device_id}</div>
                </div>
                {!d.revoked && (
                  <button type="button" className="cmd-btn danger" onClick={() => onRevokeDevice(d.device_id)}>
                    Revoke
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
