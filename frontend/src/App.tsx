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

export function App() {
  const {
    bootstrapped,
    activeTab,
    debuggerView,
    setActiveTab,
    setDebuggerView,
    setBranchDrawerOpen,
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

            {activeTab === 'compare' && <CompareView />}
            {activeTab === 'evaluate' && <EvaluationView />}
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
    </div>
  )
}

export default App
