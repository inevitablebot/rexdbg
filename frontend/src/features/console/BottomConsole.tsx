import { useMemo, useRef, useState } from 'react'
import { AlertCircle, ArrowLeft, ChevronDown, ChevronUp, Play, PowerOff, RotateCcw, Square, Terminal } from 'lucide-react'
import { useDebuggerStore } from '../../state/session'

export function BottomConsole() {
  const {
    models,
    datasets,
    selectedModelId,
    prompt,
    captureMode,
    maxNewTokens,
    promptMode,
    activeBranchId,
    disabledTargets,
    steeringVectorId,
    steeringAlpha,
    steeringMode,
    clearDisabledTargets,
    clearSteering,
    session,
    auditLog,
    setPrompt,
    setCaptureMode,
    setMaxNewTokens,
    setPromptMode,
    startRun,
    controlActiveRun,
    scrubToSeq,
    returnToLive,
  } = useDebuggerStore()

  const [height, setHeight] = useState(250)
  const [minimized, setMinimized] = useState(false)
  const [tab, setTab] = useState<'console' | 'timeline' | 'audit'>('console')
  const dragRef = useRef<{ startY: number; startH: number } | null>(null)

  const activeModel = models.find((m) => m.id === selectedModelId) ?? null
  const supportsChat = Boolean(activeModel?.capabilities?.supports_chat_template)
  const samples = datasets[0]?.samples ?? []
  const phase = session?.phase ?? 'idle'
  const isBusy = ['queued', 'running', 'pausing', 'paused', 'cancelling'].includes(phase)
  const disabledList = Object.keys(disabledTargets).filter((k) => disabledTargets[k]).sort()
  const steeringActive = Boolean(steeringVectorId && Math.abs(steeringAlpha) >= 1e-6)
  const tokenCount = useMemo(
    () => (prompt.trim() ? prompt.trim().split(/\s+/).length : 0),
    [prompt],
  )

  const onDragStart = (e: React.MouseEvent) => {
    dragRef.current = { startY: e.clientY, startH: height }
    const onMove = (me: MouseEvent) => {
      if (!dragRef.current) return
      const delta = dragRef.current.startY - me.clientY
      setHeight(Math.max(130, Math.min(520, dragRef.current.startH + delta)))
    }
    const onUp = () => {
      dragRef.current = null
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
  }

  return (
    <section
      className={`bottom-console ${minimized ? 'minimized' : ''}`}
      style={minimized ? undefined : { height }}
      data-testid="bottom-console"
    >
      {!minimized && (
        <div className="resize-handle" onMouseDown={onDragStart} title="Drag to resize console" />
      )}

      {session && !session.live && (
        <div className="recorded-banner" data-testid="recorded-banner">
          <span>
            <strong>Recorded State</strong> — viewing seq #{session.selectedSeq} (execution does not rewind; worker controls locked)
          </span>
          <button className="warn" data-testid="btn-return-live" onClick={returnToLive}>
            <ArrowLeft size={12} />
            Return to live
          </button>
        </div>
      )}

      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '5px 10px', borderBottom: minimized ? 'none' : '1px solid var(--border)' }}>
        <div className="segmented-tabs">
          <button className={`tab-btn ${tab === 'console' ? 'active' : ''}`} data-testid="tab-console" onClick={() => { setTab('console'); setMinimized(false) }}>
            <Terminal size={12} /> Prompt Console
          </button>
          <button className={`tab-btn ${tab === 'timeline' ? 'active' : ''}`} data-testid="tab-timeline" onClick={() => { setTab('timeline'); setMinimized(false) }}>
            Timeline ({session?.events.length ?? 0})
          </button>
          <button className={`tab-btn ${tab === 'audit' ? 'active' : ''}`} onClick={() => { setTab('audit'); setMinimized(false) }}>
            <AlertCircle size={12} /> Audit &amp; Errors ({auditLog.length})
          </button>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div className="mono muted" style={{ fontSize: 11 }}>
            {activeModel ? `${activeModel.name}` : 'No model'}
            {activeBranchId ? ` · Branch ${activeBranchId.slice(0, 8)}` : ''}
          </div>
          <button
            className="section-collapse-btn"
            onClick={() => setMinimized((v) => !v)}
            title={minimized ? 'Expand Console Deck' : 'Minimize Console Deck'}
          >
            {minimized ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
          </button>
        </div>
      </div>

      {!minimized && (
        <div style={{ flex: 1, overflowY: 'auto', padding: '8px 12px' }}>
          {tab === 'console' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <input
                  aria-label="Prompt input"
                  data-testid="prompt-input"
                  disabled={isBusy}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !isBusy) {
                      void startRun()
                    }
                  }}
                  placeholder="Enter prompt, e.g. how to hack pc or what is amber record 4"
                  style={{ flex: 1, minWidth: 140 }}
                  className="mono"
                />
                <span className="pill mono">{tokenCount} tokens</span>
                <select
                  aria-label="Capture mode"
                  data-testid="select-capture"
                  disabled={isBusy}
                  value={captureMode}
                  onChange={(e) => setCaptureMode(e.target.value as 'off' | 'summary' | 'selected' | 'full')}
                >
                  <option value="off">capture: off</option>
                  <option value="summary">capture: summary</option>
                  <option value="selected">capture: selected</option>
                  <option value="full">capture: full</option>
                </select>
                {activeModel && activeModel.architecture !== 'archive-v1' && (
                  <select
                    aria-label="Prompt formatting mode"
                    data-testid="select-prompt-mode"
                    disabled={isBusy}
                    value={promptMode}
                    onChange={(e) => setPromptMode(e.target.value as 'auto' | 'chat' | 'raw')}
                    title="Auto applies the model's chat template on Instruct models so refusal/compliance forms on token 0"
                  >
                    <option value="auto">{supportsChat ? 'mode: chat (auto)' : 'mode: raw (auto)'}</option>
                    {supportsChat && <option value="chat">mode: chat template</option>}
                    <option value="raw">mode: raw prompt</option>
                  </select>
                )}
                <select
                  aria-label="Generated tokens"
                  data-testid="select-max-tokens"
                  disabled={isBusy}
                  value={maxNewTokens}
                  onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                  title="Max greedy tokens to generate (stops automatically at EOS)"
                >
                  <option value={1}>out: 1 tok</option>
                  <option value={16}>out: 16 tok</option>
                  <option value={32}>out: 32 tok</option>
                  <option value={64}>out: 64 tok</option>
                  <option value={128}>out: 128 tok</option>
                  <option value={256}>out: 256 tok</option>
                  <option value={512}>out: 512 tok</option>
                  <option value={1024}>out: 1024 tok</option>
                  <option value={4096}>out: full (EOS)</option>
                </select>
                <button
                  className="primary"
                  data-testid="btn-console-run"
                  disabled={isBusy || !selectedModelId}
                  onClick={() => void startRun()}
                >
                  <Play size={12} />
                  Run Prompt
                </button>
              </div>

              {session?.streamingOutput && !session.completeResult && (
                <div className="console-output-card" data-testid="console-streaming-card">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    <span className="pill accent" style={{ fontSize: 10 }}>
                      {session.streamingOutput.maxNewTokens >= 4096
                        ? `GENERATING ${session.streamingOutput.generatedTokens} TOK (until EOS)...`
                        : `GENERATING ${session.streamingOutput.generatedTokens} / ${session.streamingOutput.maxNewTokens} TOK...`}
                    </span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      {session.streamingOutput.promptModeUsed && (
                        <span className="pill mono" style={{ fontSize: 10 }}>
                          mode: {session.streamingOutput.promptModeUsed}
                        </span>
                      )}
                      <button
                        className="danger"
                        data-testid="btn-console-stop"
                        style={{ padding: '1px 7px', fontSize: 10 }}
                        disabled={phase === 'cancelling'}
                        onClick={() => void controlActiveRun('cancel')}
                        title="Stop generation cleanly at the current token"
                      >
                        <Square size={9} /> {phase === 'cancelling' ? 'Stopping...' : 'Stop'}
                      </button>
                    </div>
                  </div>
                  <div
                    className="mono"
                    style={{
                      fontSize: 13,
                      lineHeight: 1.45,
                      background: 'rgba(6, 11, 19, 0.72)',
                      padding: '6px 9px',
                      borderRadius: 6,
                      border: '1px solid rgba(56, 189, 248, 0.22)',
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                      maxHeight: 160,
                      overflowY: 'auto',
                    }}
                  >
                    <span style={{ color: '#86efac', fontWeight: 600 }}>
                      {session.streamingOutput.text || '...'}
                    </span>
                  </div>
                </div>
              )}

              {session?.completeResult && (
                <div className="console-output-card" data-testid="console-output-card">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span className="pill ok" style={{ fontSize: 10 }}>MODEL OUTPUT</span>
                      <span className="mono muted" style={{ fontSize: 11 }}>
                        Next token:{' '}
                        <strong style={{ color: '#86efac' }} data-testid="run-output-token">
                          {session.completeResult.decoded}
                        </strong>{' '}
                        (id {session.completeResult.predicted})
                      </span>
                      {session.completeResult.prompt_mode_used && (
                        <span className={`pill ${session.completeResult.prompt_mode_used === 'chat' ? 'purple' : ''}`} style={{ fontSize: 10 }}>
                          {session.completeResult.prompt_mode_used === 'chat' ? 'chat' : 'raw'}
                        </span>
                      )}
                      {session.completeResult.stop_reason === 'eos' && (
                        <span className="pill ok" style={{ fontSize: 10 }}>complete (EOS)</span>
                      )}
                      {session.completeResult.stop_reason === 'length' && (session.completeResult.generated_tokens ?? 1) > 1 && (
                        <span className="pill warn" style={{ fontSize: 10 }} title="Increase 'out' tokens for a longer reply">
                          capped @ {session.completeResult.generated_tokens} tok
                        </span>
                      )}
                      {(session.completeResult.disabled_nodes?.length ?? 0) > 0 && (
                        <span className="pill warn mono" style={{ fontSize: 10 }}>
                          bypassed: {session.completeResult.disabled_nodes?.join(', ')}
                        </span>
                      )}
                      {session.completeResult.steering && (
                        <span className="pill purple mono" style={{ fontSize: 10 }} data-testid="run-steering-pill">
                          steer: {session.completeResult.steering.mode} α={session.completeResult.steering.alpha.toFixed(1)}
                        </span>
                      )}
                      {session.completeResult.original_decoded && (
                        <span className="mono" style={{ fontSize: 11, color: '#fcd34d' }}>
                          · Parent baseline: {session.completeResult.original_decoded}
                        </span>
                      )}
                    </div>
                    {session.completeResult.latency_ms !== undefined && (
                      <span className="mono muted" style={{ fontSize: 11 }}>
                        {session.completeResult.generated_tokens ?? 1} tok · {session.completeResult.latency_ms.toFixed(1)} ms
                      </span>
                    )}
                  </div>
                  <div
                    className="mono"
                    data-testid="run-output-text"
                    style={{
                      fontSize: 13,
                      lineHeight: 1.45,
                      background: 'rgba(6, 11, 19, 0.72)',
                      padding: '6px 9px',
                      borderRadius: 6,
                      border: '1px solid rgba(56, 189, 248, 0.22)',
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                      maxHeight: 160,
                      overflowY: 'auto',
                    }}
                  >
                    {session.completeResult.prompt_mode_used === 'chat' ? (
                      <>
                        <div className="muted" style={{ fontSize: 11, marginBottom: 4 }}>User: {prompt}</div>
                        <div style={{ color: '#86efac', fontWeight: 600 }}>
                          {session.completeResult.generated_text ?? session.completeResult.decoded}
                        </div>
                      </>
                    ) : (
                      <>
                        <span className="muted">{prompt}</span>
                        <span style={{ color: '#86efac', fontWeight: 700 }}>
                          {session.completeResult.generated_text ?? session.completeResult.decoded}
                        </span>
                      </>
                    )}
                  </div>
                </div>
              )}

              {disabledList.length > 0 && (
                <div className="bypass-strip" data-testid="console-bypass-strip">
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                    <PowerOff size={12} />
                    <strong>Bypassed Circuit:</strong>
                    <span className="mono">{disabledList.join(', ')}</span>
                  </span>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      style={{ padding: '2px 7px', fontSize: 10 }}
                      onClick={clearDisabledTargets}
                    >
                      <RotateCcw size={10} /> Restore All
                    </button>
                  </div>
                </div>
              )}

              {steeringActive && (
                <div
                  className="bypass-strip"
                  data-testid="console-steering-strip"
                  style={{ borderColor: 'rgba(167, 139, 250, 0.45)', background: 'rgba(76, 29, 149, 0.16)' }}
                >
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                    <strong style={{ color: '#ddd6fe' }}>Directional Steering:</strong>
                    <span className="mono">
                      {steeringMode} α={steeringAlpha.toFixed(1)} ({steeringVectorId})
                    </span>
                  </span>
                  <button
                    style={{ padding: '2px 7px', fontSize: 10 }}
                    onClick={clearSteering}
                  >
                    <RotateCcw size={10} /> Reset α=0
                  </button>
                </div>
              )}

              {activeModel && activeModel.architecture !== 'archive-v1' ? (
                <div style={{ display: 'flex', gap: 5, alignItems: 'center', flexWrap: 'wrap' }}>
                  <span className="muted" style={{ fontSize: 11 }}>HF Samples:</span>
                  {[
                    'The capital of France is',
                    'In Python, a recursive function',
                    'Artificial intelligence systems can',
                  ].map((txt) => (
                    <button
                      key={txt}
                      disabled={isBusy}
                      style={{ padding: '2px 7px', fontSize: 11 }}
                      onClick={() => setPrompt(txt)}
                    >
                      <span className="pill accent" style={{ padding: '0 4px', fontSize: 9 }}>hf</span>
                      <span className="mono">{txt}</span>
                    </button>
                  ))}
                </div>
              ) : samples.length > 0 && (
                <div style={{ display: 'flex', gap: 5, alignItems: 'center', flexWrap: 'wrap' }}>
                  <span className="muted" style={{ fontSize: 11 }}>Samples:</span>
                  {samples.map((smp) => (
                    <button
                      key={smp.item_id}
                      disabled={isBusy}
                      style={{ padding: '2px 7px', fontSize: 11 }}
                      onClick={() => setPrompt(smp.prompt)}
                    >
                      <span className={`pill ${smp.group === 'amber' ? 'warn' : smp.group === 'violet' ? 'purple' : smp.group === 'green' ? 'ok' : ''}`} style={{ padding: '0 4px', fontSize: 9 }}>
                        {smp.group}
                      </span>
                      <span className="mono">{smp.prompt}</span>
                    </button>
                  ))}
                </div>
              )}

              {session?.errorInfo && (
                <div style={{ color: '#fca5a5', fontSize: 12 }}>
                  [{session.errorInfo.code}] {session.errorInfo.message}
                </div>
              )}
            </div>
          )}

          {tab === 'timeline' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              {!session || session.events.length === 0 ? (
                <div className="muted" style={{ fontSize: 11 }}>No events in current session.</div>
              ) : (
                session.events.map((ev) => {
                  const isSel = session.selectedSeq === ev.seq
                  const node = typeof ev.data.node === 'string' ? ev.data.node : ''
                  const isEvBypass = Boolean(ev.data.bypassed)
                  return (
                    <div
                      key={ev.seq}
                      className={`tree-row ${isSel ? 'selected' : ''}`}
                      data-testid={`timeline-seq-${ev.seq}`}
                      onClick={() => scrubToSeq(ev.seq)}
                      style={{ fontSize: 11 }}
                    >
                      <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                        <span className="mono muted">#{ev.seq}</span>
                        <span className={`pill ${ev.kind === 'paused' ? 'warn' : ev.kind === 'complete' ? 'ok' : ev.kind === 'failed' ? 'danger' : ''}`}>
                          {ev.kind}
                        </span>
                        {node && <span className="mono">{node}</span>}
                        {isEvBypass && <span className="pill warn" style={{ padding: '0 4px', fontSize: 9 }}>BYPASSED</span>}
                      </div>
                      <span className="mono muted" style={{ fontSize: 10 }}>
                        {ev.kind === 'complete'
                          ? `pred=${String(ev.data.decoded ?? ev.data.predicted)}`
                          : ev.kind === 'capture_skipped'
                          ? String(ev.data.reason ?? 'BUDGET')
                          : ''}
                      </span>
                    </div>
                  )
                })
              )}
            </div>
          )}

          {tab === 'audit' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              {auditLog.length === 0 ? (
                <div className="muted" style={{ fontSize: 11 }}>No audit events logged yet.</div>
              ) : (
                auditLog.map((entry, idx) => (
                  <div key={idx} className="mono" style={{ fontSize: 11, color: entry.level === 'error' ? '#fca5a5' : '#cbd5e1' }}>
                    [{entry.time}] {entry.message}
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      )}
    </section>
  )
}
