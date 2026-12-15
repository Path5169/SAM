import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Mic, MicOff, Paperclip, Radio, Send, Square, Star, X } from 'lucide-react';
import type { Message } from '../types';
import { MarkdownContent } from './MarkdownContent';

interface Props {
  messages: Message[];
  isGenerating: boolean;
  thinkingDetail?: string;
  micEnabled: boolean;
  voicePhase: string;
  onSend: (text: string, attachment?: { name: string; mime: string; data_b64: string } | null) => void;
  onStop: () => void;
  onToggleMic: () => void;
  onPttStart: () => void;
  onPttStop: (audioB64: string) => void;
  onRateMessage?: (messageId: string, rating: number) => void;
  showRating?: boolean;
  sideMode?: boolean;
  fullPage?: boolean;
}

export const CommandSurface: React.FC<Props> = ({
  messages,
  isGenerating,
  thinkingDetail,
  micEnabled,
  voicePhase,
  onSend,
  onStop,
  onToggleMic,
  onPttStart,
  onPttStop,
  onRateMessage,
  showRating = false,
  sideMode = false,
  fullPage = false,
}) => {
  const [expanded, setExpanded] = useState(false);
  const [showAllMessages, setShowAllMessages] = useState(false);
  const [text, setText] = useState('');
  const [attachment, setAttachment] = useState<{ name: string; mime: string; data_b64: string } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [pttActive, setPttActive] = useState(false);
  const [ratings, setRatings] = useState<Record<string, number>>({});
  const fileRef = useRef<HTMLInputElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const messagesBoxRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const lastMsgContent = messages.length > 0 ? messages[messages.length - 1].content : '';
  useEffect(() => {
    if (expanded || sideMode || fullPage) {
      const box = messagesBoxRef.current;
      if (box) {
        box.scrollTop = box.scrollHeight;
      } else {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
      }
    }
  }, [expanded, sideMode, fullPage, messages.length, lastMsgContent, thinkingDetail]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 110)}px`;
  }, [text]);

  const togglePtt = async () => {
    if (pttActive && recorderRef.current) {
      recorderRef.current.stop();
      setPttActive(false);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunksRef.current = [];
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' });
        const reader = new FileReader();
        reader.onload = () => {
          const b64 = String(reader.result || '').split(',')[1] || '';
          onPttStop(b64);
        };
        reader.readAsDataURL(blob);
      };
      recorderRef.current = rec;
      onPttStart();
      rec.start();
      setPttActive(true);
    } catch {
      setPttActive(false);
    }
  };

  const submit = (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = text.trim();
    if (!trimmed && !attachment) return;
    onSend(trimmed, attachment);
    setText('');
    setAttachment(null);
    setExpanded(true);
  };

  const attachFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const b64 = String(reader.result || '').split(',')[1] || '';
      const fallbackExt = file.type && file.type.startsWith('image/')
        ? (file.type.split('/')[1] || 'png').replace('jpeg', 'jpg')
        : 'bin';
      const name = file.name && file.name.trim() ? file.name : `pasted-image-${Date.now()}.${fallbackExt}`;
      setAttachment({ name, mime: file.type || 'application/octet-stream', data_b64: b64 });
    };
    reader.readAsDataURL(file);
  };

  const handlePaste = (e: React.ClipboardEvent) => {
    const items = e.clipboardData?.items;
    if (items) {
      for (let i = 0; i < items.length; i += 1) {
        const item = items[i];
        if (item.kind === 'file' && item.type.startsWith('image/')) {
          const blob = item.getAsFile();
          if (blob) {
            e.preventDefault();
            const ext = (item.type.split('/')[1] || 'png').replace('jpeg', 'jpg');
            const named = blob.name && blob.name !== 'image.png'
              ? blob
              : new File([blob], `pasted-image-${Date.now()}.${ext}`, { type: item.type });
            attachFile(named);
            return;
          }
        }
      }
    }
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      const file = files[0];
      if (file.type.startsWith('image/')) {
        e.preventDefault();
        attachFile(file);
      }
    }
  };

  const recent = showAllMessages ? messages : messages.slice(-24);
  const hiddenCount = Math.max(0, messages.length - recent.length);

  return (
    <div
      className={`command-surface ${expanded ? 'expanded' : 'collapsed'} ${sideMode ? 'side-command-surface' : ''} ${fullPage ? 'fullpage-command-surface' : ''} ${dragging ? 'drag-over' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer?.files?.[0];
        if (file) attachFile(file);
      }}
    >
      {(expanded || sideMode || fullPage) && (
        <div className="cs-sheet">
          {!fullPage && (
            <div className="cs-sheet-head">
              <span>Command Thread</span>
              <div className="cs-sheet-meta">
                {voicePhase !== 'idle' && <span className="os-badge st-processing">Voice: {voicePhase}</span>}
                {!sideMode && <button type="button" className="icon-ghost" onClick={() => setExpanded(false)} title="Minimize" aria-label="Minimize conversation">
                  <ChevronDown size={15} />
                </button>}
              </div>
            </div>
          )}
          <div className="cs-messages" ref={messagesBoxRef}>
            {hiddenCount > 0 && (
              <button
                type="button"
                className="cmd-btn"
                style={{ alignSelf: 'center', fontSize: '11px', marginBottom: '6px' }}
                onClick={() => setShowAllMessages(true)}
              >
                Show {hiddenCount} earlier message{hiddenCount === 1 ? '' : 's'}
              </button>
            )}
            {recent.length === 0 ? (
              fullPage ? (
                <div className="chat-welcome">
                  <h1>How can I help today?</h1>
                  <p>SAM runs locally on your Windows PC and keeps your data private.</p>
                  <div className="chat-prompt-chips">
                    {[
                      'Check my upcoming schedule',
                      'Search my recent emails',
                      'What apps are running right now?',
                      'Find a file on my computer',
                    ].map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        className="chat-prompt-chip"
                        onClick={() => onSend(prompt, null)}
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="cs-empty">Ask SAM anything, check your schedule or inbox, or request a task.</div>
              )
            ) : (
              recent.map((m) => (
                <div key={m.id} className={`cs-msg role-${m.role}`}>
                  <div className="cs-msg-role">{m.role === 'user' ? 'You' : 'SAM'}</div>
                  <div className="cs-msg-body">
                    {m.content
                      ? (m.role === 'assistant' ? <MarkdownContent content={m.content} /> : m.content)
                      : (m.status === 'thinking' ? (thinkingDetail || 'Thinking…') : '')}
                    {Array.isArray(m.attachments) && m.attachments.map((att, idx) =>
                      att.type === 'image' && att.data_b64 ? (
                        <div key={idx} style={{ marginTop: '8px' }}>
                          <img
                            src={`data:${att.mime || 'image/png'};base64,${att.data_b64}`}
                            alt={att.name || 'Generated image'}
                            style={{ maxWidth: '100%', maxHeight: '360px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.12)' }}
                          />
                        </div>
                      ) : null
                    )}
                    {showRating && onRateMessage && m.role === 'assistant' && m.status !== 'thinking' && m.content && (
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: '4px',
                          marginTop: '6px',
                          opacity: ratings[m.id] ? 0.95 : 0.6,
                          fontSize: '11px',
                        }}
                        title="Rate response for future model fine-tuning"
                      >
                        {[1, 2, 3, 4, 5].map((star) => {
                          const active = (ratings[m.id] || 0) >= star;
                          return (
                            <button
                              key={star}
                              type="button"
                              onClick={() => {
                                setRatings((prev) => ({ ...prev, [m.id]: star }));
                                onRateMessage(m.id, star);
                              }}
                              style={{
                                background: 'transparent',
                                border: 'none',
                                padding: '2px',
                                cursor: 'pointer',
                                color: active ? '#facc15' : '#94a3b8',
                                display: 'inline-flex',
                                alignItems: 'center',
                              }}
                              aria-label={`Rate ${star} of 5`}
                            >
                              <Star size={12} fill={active ? '#facc15' : 'none'} />
                            </button>
                          );
                        })}
                        {ratings[m.id] ? (
                          <span style={{ color: '#94a3b8', marginLeft: '4px' }}>
                            {ratings[m.id] >= 4 ? 'Curated' : `${ratings[m.id]}/5`}
                          </span>
                        ) : null}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>
      )}

      {attachment && (
        <div
          className="cs-attachment-preview"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            padding: '6px 10px',
            marginBottom: '6px',
            borderRadius: '8px',
            background: 'rgba(15, 23, 42, 0.85)',
            border: '1px solid rgba(56, 189, 248, 0.25)',
            fontSize: '12px',
          }}
        >
          {attachment.mime.startsWith('image/') && attachment.data_b64 && (
            <img
              src={`data:${attachment.mime};base64,${attachment.data_b64}`}
              alt={attachment.name}
              style={{ width: '36px', height: '36px', objectFit: 'cover', borderRadius: '4px' }}
            />
          )}
          <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {attachment.name}
          </span>
          <button
            type="button"
            className="icon-ghost"
            onClick={() => {
              setAttachment(null);
              if (fileRef.current) fileRef.current.value = '';
            }}
            title="Remove attachment"
            aria-label="Remove attachment"
          >
            <X size={13} />
          </button>
        </div>
      )}

      <form className="cs-bar" onSubmit={submit}>
        <input
          ref={fileRef}
          type="file"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) attachFile(file);
            e.target.value = '';
          }}
        />
        <button type="button" className="icon-ghost" onClick={() => fileRef.current?.click()} title="Attach file">
          <Paperclip size={15} />
        </button>
        <button
          type="button"
          className={`icon-ghost ${micEnabled ? 'active-mic' : ''}`}
          onClick={onToggleMic}
          title={micEnabled ? 'Disable server microphone' : 'Enable server microphone'}
        >
          {micEnabled ? <Mic size={15} /> : <MicOff size={15} />}
        </button>
        <button
          type="button"
          className={`icon-ghost ${pttActive ? 'active-mic' : ''}`}
          onClick={togglePtt}
          title={pttActive ? 'Stop Push-to-Talk recording' : 'Browser Push-to-Talk'}
        >
          <Radio size={15} />
        </button>
        <textarea
          ref={textareaRef}
          rows={1}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onPaste={handlePaste}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
          onFocus={() => {
            if (messages.length > 0) setExpanded(true);
          }}
          placeholder={attachment ? `Attached ${attachment.name} — enter instruction…` : 'Ask SAM or type / for commands…'}
        />
        {messages.length > 0 && !sideMode && !fullPage && (
          <button
            type="button"
            className="icon-ghost"
            onClick={() => setExpanded((v) => !v)}
            title={expanded ? 'Collapse thread' : 'Show recent thread'}
          >
            {expanded ? <ChevronDown size={15} /> : <ChevronUp size={15} />}
          </button>
        )}
        {isGenerating ? (
          <button type="button" className="cs-action stop" onClick={onStop}>
            <Square size={13} /> Stop
          </button>
        ) : (
          <button type="submit" className="cs-action send" aria-label="Send command">
            <Send size={13} />
          </button>
        )}
      </form>
    </div>
  );
};
