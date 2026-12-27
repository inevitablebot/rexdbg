import { useEffect, useState } from 'react'
import { X } from 'lucide-react'
import { useDebuggerStore } from './state/session'
import { DebugToolbar } from './features/toolbar/DebugToolbar'
import { ExplorerSidebar } from './features/explorer/ExplorerSidebar'
import { ExecutionGraph } from './features/graph/ExecutionGraph'
import { PredictionView } from './features/graph/PredictionView'
import { DisassemblyView } from './features/graph/DisassemblyView'
import { TensorInspector } from './features/inspector/TensorInspector'
import { BottomConsole } from './features/console/BottomConsole'
import { BranchDrawer } from './features/edits/BranchDrawer'
import { CompareView } from './features/compare/CompareView'
import { EvaluationView } from './features/compare/EvaluationView'
import { ResearchStudioView } from './features/studio/ResearchStudioView'
import { CommandPalette } from './features/command/CommandPalette'
import { BlockXRayView } from './features/xray/BlockXRayView'

export function App() {
  const {
    bootstrapped,
    activeTab,
    debuggerView,
    setActiveTab,
    setDebuggerView,
    setBranchDrawerOpen,
    setCommandPaletteOpen,
    models,
    selectedModelId,
    breakpoints,
    disabledTargets,
    steeringVectorId,
    steeringAlpha,
    activeDeltaBranchId,
    setActiveDeltaBranchId,
    startRun,
    controlActiveRun,
    toggleBreakpoint,
    refreshModels,
    importInboxCandidate,
    session,
    lastError,
    clearError,
    init,
  } = useDebuggerStore()

  const [inspectorOpen, setInspectorOpen] = useState(() =>
    typeof window === 'undefined' ? true : window.innerWidth > 1100,
  )

  useEffect(() => {
    void init()
  }, [init])

  useEffect(() => {
    const bridge = window.rexdbgDesktop
    if (!bridge) return
    const unsubMenu = bridge.onMenuAction((action) => {
      switch (action) {
        case 'run-continue': {
          const phase = useDebuggerStore.getState().session?.phase
          if (phase === 'paused') void controlActiveRun('continue')
          else void startRun()
          break
        }
        case 'pause':
          void controlActiveRun('pause')
          break
        case 'step-over':
          void controlActiveRun('over')
          break
        case 'step-into':
          void controlActiveRun('into')
          break
        case 'cancel':
          void controlActiveRun('cancel')
          break
        case 'toggle-bp': {
          const node = useDebuggerStore.getState().session?.selectedNode
          if (node) toggleBreakpoint(node)
          break
        }
        case 'open-branch':
          setBranchDrawerOpen(true)
          break
        case 'tab-debugger':
          setActiveTab('debugger')
          break
        case 'tab-compare':
          setActiveTab('compare')
          break
        case 'tab-evaluate':
          setActiveTab('evaluate')
          break
      }
    })
    const unsubImport = bridge.onModelImported?.((candidateId) => {
      void refreshModels().then(() => importInboxCandidate(candidateId))
    })
    return () => {
      unsubMenu()
      unsubImport?.()
    }
  }, [controlActiveRun, importInboxCandidate, refreshModels, setActiveTab, setBranchDrawerOpen, startRun, toggleBreakpoint])

  void session

  return (
    <div className="app-shell">
      <DebugToolbar
        inspectorOpen={inspectorOpen}
        onToggleInspector={() => setInspectorOpen((v) => !v)}
      />

      {lastError && (
        <div className="error-banner" role="alert" data-testid="error-banner">
          <span>{lastError}</span>
          <button onClick={clearError} style={{ padding: '2px 6px' }}>
            <X size={12} />
          </button>
        </div>
      )}

      {!bootstrapped ? (
        <div style={{ padding: 24 }} className="muted">Connecting to RexDBG local controller...</div>
      ) : (
        <div className="workspace-body">
          <ExplorerSidebar />

          <main className="center-pane">
            {activeTab === 'debugger' && (
              <>
                <div className="center-canvas">
                  <div className="segmented-tabs canvas-view-dock" data-testid="canvas-view-dock">
                    <button
                      className={`tab-btn ${debuggerView === 'graph' ? 'active' : ''}`}
                      data-testid="subtab-graph"
                      onClick={() => setDebuggerView('graph')}
                    >
                      Execution Graph
                    </button>
                    <button
                      className={`tab-btn ${debuggerView === 'prediction' ? 'active' : ''}`}
                      data-testid="subtab-prediction"
                      onClick={() => setDebuggerView('prediction')}
                    >
                      Prediction Trajectory
                    </button>
                    <button
                      className={`tab-btn ${debuggerView === 'disassembly' ? 'active' : ''}`}
                      data-testid="subtab-disassembly"
                      onClick={() => setDebuggerView('disassembly')}
                    >
                      Disassembly
                    </button>
                  </div>
                  {debuggerView === 'graph' && <ExecutionGraph />}
                  {debuggerView === 'prediction' && <PredictionView />}
                  {debuggerView === 'disassembly' && <DisassemblyView />}
                </div>

                <BottomConsole />
              </>
            )}

            {activeTab === 'xray' && <BlockXRayView />}
            {activeTab === 'compare' && <CompareView />}
            {activeTab === 'evaluate' && <EvaluationView />}
            {activeTab === 'studio' && <ResearchStudioView />}
          </main>

          {activeTab === 'debugger' && (
            <TensorInspector
              open={inspectorOpen}
              onClose={() => setInspectorOpen(false)}
            />
          )}
        </div>
      )}

      <BranchDrawer />
      <CommandPalette />

      {bootstrapped && (
        <footer className="telemetry-bar" data-testid="telemetry-statusbar">
          <div className="telemetry-group">
            {(() => {
              const m = models.find((x) => x.id === selectedModelId)
              return m ? (
                <>
                  <span className="telemetry-item mono">
                    <span className="status-dot-ok" /> {m.name}
                  </span>
                  <span className="telemetry-sep">·</span>
                  <span className="telemetry-item mono muted">{m.architecture} · {m.config.layers}L×{m.config.width}d</span>
                </>
              ) : (
                <span className="telemetry-item muted">No model selected</span>
              )
            })()}
            {steeringVectorId && Math.abs(steeringAlpha) >= 1e-6 && (
              <>
                <span className="telemetry-sep">·</span>
                <span className="telemetry-item mono" style={{ color: '#c4b5fd' }}>α={steeringAlpha.toFixed(1)}</span>
              </>
            )}
            {activeDeltaBranchId && (
              <>
                <span className="telemetry-sep">·</span>
                <button
                  data-testid="telemetry-unmount-delta"
                  className="telemetry-item mono"
                  style={{
                    background: 'rgba(139, 92, 246, 0.2)',
                    border: '1px solid rgba(167, 139, 250, 0.45)',
                    color: '#ddd6fe',
                    borderRadius: 4,
                    padding: '0 6px',
                    fontSize: 10,
                    cursor: 'pointer',
                  }}
                  onClick={() => setActiveDeltaBranchId(null)}
                  title="Mounted live LoRA delta branch — click to unmount"
                >
                  LoRA: {activeDeltaBranchId} ×
                </button>
              </>
            )}
            {Object.values(disabledTargets).filter(Boolean).length > 0 && (
              <>
                <span className="telemetry-sep">·</span>
                <span className="telemetry-item mono" style={{ color: '#fcd34d' }}>
                  {Object.values(disabledTargets).filter(Boolean).length} bypassed
                </span>
              </>
            )}
            <span className="telemetry-sep">·</span>
            <span className="telemetry-item mono muted">{Object.keys(breakpoints).length} BP</span>
          </div>
          <div className="telemetry-group">
            <span className="telemetry-item muted mono" style={{ fontSize: 10 }}>F5 Run · F9 BP · F10 Over · F11 Into</span>
            <button
              className="telemetry-cmd-btn mono"
              onClick={() => setCommandPaletteOpen(true)}
            >
              Ctrl+K Palette
            </button>
          </div>
        </footer>
      )}
    </div>
  )
}

export default App
