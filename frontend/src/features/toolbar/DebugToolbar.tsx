import { useEffect } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  CircleDot,
  Cpu,
  GitBranch,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  PowerOff,
  RotateCcw,
  Search,
  SkipForward,
  Square,
  StepForward,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { useDebuggerStore } from '../../state/session'

interface DebugToolbarProps {
  inspectorOpen: boolean
  onToggleInspector: () => void
}

export function DebugToolbar({ inspectorOpen, onToggleInspector }: DebugToolbarProps) {
  const {
    activeTab,
    setActiveTab,
    models,
    selectedModelId,
    activeBranchId,
    disabledTargets,
    leftPaneOpen,
    setLeftPaneOpen,
    setCommandPaletteOpen,
    clearDisabledTargets,
    session,
    connectionState,
    startRun,
    controlActiveRun,
    toggleBreakpoint,
    setBranchDrawerOpen,
    rollbackToModel,
  } = useDebuggerStore()

  const activeModel = models.find((m) => m.id === selectedModelId) ?? null
  const phase = session?.phase ?? 'idle'
  const isLive = session?.live ?? true
  const isRunning = phase === 'running' || phase === 'pausing'
  const isPaused = phase === 'paused'
  const isActive = phase === 'queued' || phase === 'running' || phase === 'pausing' || phase === 'paused' || phase === 'cancelling'
  const selectedNode = session?.selectedNode
  const disabledList = Object.keys(disabledTargets).filter((k) => disabledTargets[k])

  const handleRunOrContinue = () => {
    if (isPaused) {
      void controlActiveRun('continue')
    } else if (!isActive) {
      void startRun()
    }
  }

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return
      }
      if (e.key === 'F5') {
        e.preventDefault()
        if (isPaused) void controlActiveRun('continue')
        else if (!isActive) void startRun()
      } else if (e.key === 'F9') {
        e.preventDefault()
        if (selectedNode) toggleBreakpoint(selectedNode)
      } else if (e.key === 'F10') {
        e.preventDefault()
        if (isPaused && isLive) void controlActiveRun('over')
      } else if (e.key === 'F11') {
        e.preventDefault()
        if (isPaused && isLive) void controlActiveRun('into')
      } else if (e.key === 'Escape') {
        e.preventDefault()
        if (isActive) void controlActiveRun('cancel')
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [isPaused, isActive, isLive, selectedNode, controlActiveRun, startRun, toggleBreakpoint])

  const phaseBadge = () => {
    switch (phase) {
      case 'paused':
        return <span className="pill warn"><Pause size={12} /> Paused {session?.pausedNode ?? ''}</span>
      case 'running':
      case 'pausing':
      case 'queued':
        return <span className="pill accent"><Activity size={12} /> {phase}</span>
      case 'complete':
        return <span className="pill ok"><CheckCircle2 size={12} /> Complete</span>
      case 'cancelled':
      case 'cancelling':
        return <span className="pill warn"><Square size={12} /> {phase}</span>
      case 'failed':
        return <span className="pill danger"><AlertTriangle size={12} /> Failed</span>
      default:
        return <span className="pill"><CircleDot size={12} /> Idle</span>
    }
  }

  return (
    <header className="toolbar">
      <div className="toolbar-group">
        <div className="brand">
          <span className={`brand-led ${isRunning ? 'live' : isPaused ? 'paused' : ''}`} />
          <Cpu size={15} />
          <span>RexDBG</span>
        </div>

        <button
          onClick={() => setLeftPaneOpen(!leftPaneOpen)}
          title={leftPaneOpen ? 'Collapse Left Explorer' : 'Open Left Explorer'}
          data-testid="btn-toggle-explorer"
          style={{ padding: '4px 7px' }}
        >
          {leftPaneOpen ? <PanelLeftClose size={14} /> : <PanelLeftOpen size={14} />}
        </button>

        <button
          className="primary"
          data-testid="btn-run-continue"
          disabled={isActive && !isPaused}
          onClick={handleRunOrContinue}
          title={isPaused ? 'Continue execution (F5)' : 'Run prompt (F5)'}
        >
          <Play size={13} />
          {isPaused ? 'Continue' : 'Run'}
        </button>

        <button
          data-testid="btn-pause"
          disabled={!isRunning}
          onClick={() => void controlActiveRun('pause')}
          title="Pause at next boundary"
        >
          <Pause size={13} />
          Pause
        </button>

        <button
          data-testid="btn-step-over"
          disabled={!isPaused || !isLive}
          onClick={() => void controlActiveRun('over')}
          title="Step over block (F10)"
        >
          <SkipForward size={13} />
          Over
        </button>

        <button
          data-testid="btn-step-into"
          disabled={!isPaused || !isLive}
          onClick={() => void controlActiveRun('into')}
          title="Step into next boundary (F11)"
        >
          <StepForward size={13} />
          Into
        </button>

        <button
          className="danger"
          data-testid="btn-cancel"
          disabled={!isActive}
          onClick={() => void controlActiveRun('cancel')}
          title="Cancel run (Esc)"
        >
          <Square size={13} />
          Cancel
        </button>

        <button
          data-testid="btn-toggle-bp"
          disabled={!selectedNode}
          onClick={() => selectedNode && toggleBreakpoint(selectedNode)}
          title="Toggle breakpoint on selected node (F9)"
        >
          <CircleDot size={13} />
          BP
        </button>

        <button
          data-testid="btn-branch-drawer"
          onClick={() => setBranchDrawerOpen(true)}
          title="Open branch editor and parameter restoration"
        >
          <GitBranch size={13} />
          Branch {activeBranchId ? `(${activeBranchId.slice(0, 6)})` : ''}
        </button>

        {activeModel?.parent && (
          <button
            data-testid="btn-rollback"
            onClick={() => activeModel.parent && void rollbackToModel(activeModel.parent)}
            title="Roll back to verified parent checkpoint"
          >
            <RotateCcw size={13} />
            Rollback
          </button>
        )}
      </div>

      <div className="segmented-tabs">
        <button
          className={`tab-btn ${activeTab === 'debugger' ? 'active' : ''}`}
          data-testid="tab-debugger"
          onClick={() => setActiveTab('debugger')}
        >
          Debugger
        </button>
        <button
          className={`tab-btn ${activeTab === 'xray' ? 'active' : ''}`}
          data-testid="tab-xray"
          onClick={() => setActiveTab('xray')}
          title="x64dbg Bare-Metal Block X-Ray: Every-Neuron Decompiler, OV Heads, Registers, IEEE-754 Hex Dump, Backward Taint & Memory Map"
          style={activeTab === 'xray' ? { color: '#00ff9c', borderColor: 'rgba(0,255,156,0.5)' } : { color: '#00ff9c' }}
        >
          X-Ray
        </button>
        <button
          className={`tab-btn ${activeTab === 'compare' ? 'active' : ''}`}
          data-testid="tab-compare"
          onClick={() => setActiveTab('compare')}
        >
          Compare
        </button>
        <button
          className={`tab-btn ${activeTab === 'evaluate' ? 'active' : ''}`}
          data-testid="tab-evaluate"
          onClick={() => setActiveTab('evaluate')}
          title="Candidate Sweep & Paired Evaluation"
        >
          Evaluate
        </button>
        <button
          className={`tab-btn ${activeTab === 'studio' ? 'active' : ''}`}
          data-testid="tab-studio"
          onClick={() => setActiveTab('studio')}
          title="Research Studio: Path Patching, DeepRefusal Benchmark, Plugins & LoRA Delta Branches"
        >
          Studio
        </button>
      </div>

      <div className="toolbar-group">
        <button
          className="cmd-trigger-btn"
          data-testid="btn-command-palette"
          onClick={() => setCommandPaletteOpen(true)}
          title="Command Palette (Ctrl+K)"
        >
          <Search size={11} />
          <span className="mono" style={{ fontSize: 10 }}>Ctrl+K</span>
        </button>
        {disabledList.length > 0 && (
          <button
            className="warn"
            style={{ padding: '3px 8px', fontSize: 11 }}
            onClick={clearDisabledTargets}
            title={`Bypassed: ${disabledList.join(', ')} — click to re-enable all`}
            data-testid="toolbar-bypass-pill"
          >
            <PowerOff size={12} />
            {disabledList.length} OFF
          </button>
        )}
        {activeModel && (
          <span className="pill purple mono toolbar-model-pill" title={`${activeModel.name} (${activeModel.id})`}>
            {activeModel.name}
          </span>
        )}
        {phaseBadge()}
        {connectionState !== 'disconnected' && (
          <span
            className={`pill ${connectionState === 'connected' ? 'ok' : 'warn'}`}
            title="Live trace stream connection"
          >
            {connectionState === 'connected' ? <Wifi size={12} /> : <WifiOff size={12} />}
            {connectionState}
          </span>
        )}
        {activeTab === 'debugger' && (
          <button
            onClick={onToggleInspector}
            data-testid="btn-toggle-inspector"
            title={inspectorOpen ? 'Hide Tensor Inspector' : 'Open Tensor Inspector'}
            style={{ padding: '4px 7px' }}
          >
            {inspectorOpen ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
          </button>
        )}
      </div>
    </header>
  )
}
