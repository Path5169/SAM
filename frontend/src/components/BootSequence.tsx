import React, { useEffect, useState } from 'react';

interface Props {
  wsState: 'connecting' | 'connected' | 'disconnected';
  residentModel: string;
  onComplete: () => void;
}

const BOOT_SUBSYSTEMS = [
  { id: 'core', label: 'Cognitive Core', detail: 'Executive planner & loop' },
  { id: 'llm', label: 'Local LLM Gateway', detail: 'Ollama inference bridge' },
  { id: 'mem', label: 'Memory & Knowledge', detail: 'Episodic + semantic graph' },
  { id: 'voice', label: 'Perception & Voice', detail: 'Vision + speech pipeline' },
  { id: 'vault', label: 'Security Vault', detail: 'Windows DPAPI encrypted' },
];

export const BootSequence: React.FC<Props> = ({ wsState, residentModel, onComplete }) => {
  const [stage, setStage] = useState(0);
  const [minElapsed, setMinElapsed] = useState(false);
  const [exiting, setExiting] = useState(false);

  // Advance subsystem checklist smoothly on mount
  useEffect(() => {
    const timers: number[] = [];
    BOOT_SUBSYSTEMS.forEach((_, idx) => {
      timers.push(window.setTimeout(() => setStage(idx + 1), 220 + idx * 240));
    });
    timers.push(window.setTimeout(() => setMinElapsed(true), 1650));
    return () => timers.forEach((t) => window.clearTimeout(t));
  }, []);

  const triggerExit = React.useCallback(() => {
    if (exiting) return;
    setExiting(true);
    window.setTimeout(onComplete, 420);
  }, [exiting, onComplete]);

  // Auto-complete once minimum showcase time has elapsed and WS is connected (or after 3.8s max fallback)
  useEffect(() => {
    if (minElapsed && wsState === 'connected') {
      triggerExit();
    }
  }, [minElapsed, wsState, triggerExit]);

  useEffect(() => {
    const fallback = window.setTimeout(() => triggerExit(), 3800);
    return () => window.clearTimeout(fallback);
  }, [triggerExit]);

  // Allow Esc key to skip immediately
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') triggerExit();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [triggerExit]);

  return (
    <div
      className={`sam-boot-overlay ${exiting ? 'is-exiting' : ''}`}
      role="status"
      aria-live="polite"
      aria-label="SAM Command Center initializing"
    >
      <div className="sam-boot-grid" aria-hidden="true" />
      <div className="sam-boot-card">
        <div className="sam-boot-orb-wrap" aria-hidden="true">
          <svg className="sam-boot-svg" viewBox="0 0 180 180" width="152" height="152">
            <defs>
              <radialGradient id="samCoreGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#d6a15c" stopOpacity="0.95" />
                <stop offset="55%" stopColor="#c9935b" stopOpacity="0.35" />
                <stop offset="100%" stopColor="#8895a5" stopOpacity="0" />
              </radialGradient>
            </defs>
            <circle cx="90" cy="90" r="82" className="sam-ring sam-ring-outer" />
            <circle cx="90" cy="90" r="62" className="sam-ring sam-ring-mid" />
            <circle cx="90" cy="90" r="42" className="sam-ring sam-ring-inner" />
            <circle cx="90" cy="90" r="34" fill="url(#samCoreGlow)" className="sam-core-pulse" />
            <circle cx="90" cy="90" r="10" fill="#f3f5f8" className="sam-core-dot" />
          </svg>
        </div>

        <div className="sam-boot-brand">
          <span className="sam-boot-kicker">PERSONAL AI COMPANION</span>
          <h1 className="sam-boot-title">SAM</h1>
          <p className="sam-boot-sub">
            {wsState === 'connected'
              ? `Ready · ${residentModel || 'Local model'}`
              : 'Starting local assistant…'}
          </p>
        </div>

        <ul className="sam-boot-steps">
          {BOOT_SUBSYSTEMS.map((sub, idx) => {
            const active = stage > idx;
            const current = stage === idx;
            return (
              <li
                key={sub.id}
                className={`sam-boot-step ${active ? 'is-ready' : ''} ${current ? 'is-loading' : ''}`}
              >
                <span className="sam-step-dot" aria-hidden="true" />
                <span className="sam-step-label">{sub.label}</span>
                <span className="sam-step-detail">{sub.detail}</span>
                <span className="sam-step-state">{active ? 'ONLINE' : current ? 'INIT' : 'WAIT'}</span>
              </li>
            );
          })}
        </ul>

        <button
          type="button"
          className="sam-boot-skip"
          onClick={triggerExit}
          aria-label="Skip boot animation"
        >
          Enter Workspace <span aria-hidden="true">→</span>
        </button>
      </div>
    </div>
  );
};
