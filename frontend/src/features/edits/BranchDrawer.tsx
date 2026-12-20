import { useEffect, useState } from 'react'
import { GitBranch, Play, RotateCcw, Save, X } from 'lucide-react'
import type { BranchRecord } from '../../api/types'
import { useDebuggerStore } from '../../state/session'

const ALPHAS = [0, 0.25, 0.5, 0.75, 1]

export function BranchDrawer() {
  const {
    branchDrawerOpen,
    setBranchDrawerOpen,
    models,
    branches,
    selectedModelId,
    activeBranchId,
    prompt,
    session,
    submitBranch,
    saveReadyBranch,
    startRun,
    rollbackToModel,
    cancelAndReplayInBranch,
  } = useDebuggerStore()

  const rDefault = models.find((m) => m.id === selectedModelId) ?? models.find((m) => m.name === 'R') ?? models[0]
  const uDefault =
    models.find((m) => m.id === rDefault?.parent) ??
    models.find((m) => m.name === 'U') ??
    models[0]

  const [parentId, setParentId] = useState(rDefault?.id ?? '')
  const [referenceId, setReferenceId] = useState(uDefault?.id ?? '')
  const [operation, setOperation] = useState<'archive_substitute' | 'archive_restore' | 'archive_full'>('archive_restore')
  const [block, setBlock] = useState(1)
  const [alpha, setAlpha] = useState(0.5)
  const [previewPrompt, setPreviewPrompt] = useState(prompt)
  const [busy, setBusy] = useState(false)
  const [latestBranch, setLatestBranch] = useState<BranchRecord | null>(null)

  useEffect(() => {
    if (selectedModelId && !parentId) setParentId(selectedModelId)
  }, [selectedModelId, parentId])

  useEffect(() => {
    if (uDefault && !referenceId) setReferenceId(uDefault.id)
  }, [uDefault, referenceId])

  useEffect(() => {
    if (prompt && !previewPrompt) setPreviewPrompt(prompt)
  }, [prompt, previewPrompt])

  useEffect(() => {
    if (activeBranchId) {
      const found = branches.find((b) => b.id === activeBranchId)
      if (found) setLatestBranch(found)
    }
  }, [activeBranchId, branches])

  useEffect(() => {
    if (!branchDrawerOpen) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setBranchDrawerOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [branchDrawerOpen, setBranchDrawerOpen])

  if (!branchDrawerOpen) return null

  const parentModel = models.find((m) => m.id === parentId)
  const isReadOnlyParent = Boolean(parentModel && !parentModel.capabilities.supports_editing)
  const maxBlock = Math.max(0, (parentModel?.config.layers ?? 4) - 1)
  const isPaused = session?.phase === 'paused'
  const activeRun = ['queued', 'running', 'pausing', 'paused', 'cancelling'].includes(session?.phase ?? '')

  const handleBuildPreview = async () => {
    setBusy(true)
    try {
      const branch = await submitBranch({
        parent: parentId,
        reference: referenceId,
        operation,
        block,
        alpha,
        preview_prompt: previewPrompt,
      })
      if (branch) setLatestBranch(branch)
    } finally {
      setBusy(false)
    }
  }

  const handleSave = async () => {
    if (!latestBranch) return
    setBusy(true)
    try {
      await saveReadyBranch(latestBranch.id)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="drawer-backdrop" onClick={() => setBranchDrawerOpen(false)}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()} data-testid="branch-drawer">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <strong style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 15 }}>
            <GitBranch size={16} /> Branch &amp; Intervention Editor
          </strong>
          <button data-testid="btn-close-branch-drawer" onClick={() => setBranchDrawerOpen(false)}><X size={14} /></button>
        </div>

        <div className="muted" style={{ fontSize: 11 }}>
          Create either a transient activation substitution (runtime-only, non-saveable) or a persistent block/full parameter restoration checkpoint.
        </div>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          Parent (Restricted Model R)
          <select value={parentId} onChange={(e) => setParentId(e.target.value)} data-testid="branch-parent-select">
            {models.map((m) => (
              <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 10)})</option>
            ))}
          </select>
        </label>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          Reference (Unrestricted Ancestor U)
          <select value={referenceId} onChange={(e) => setReferenceId(e.target.value)} data-testid="branch-ref-select">
            {models.map((m) => (
              <option key={m.id} value={m.id}>{m.name} ({m.id.slice(0, 10)})</option>
            ))}
          </select>
        </label>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          Intervention Operation
          <select
            value={operation}
            data-testid="branch-op-select"
            onChange={(e) => setOperation(e.target.value as 'archive_substitute' | 'archive_restore' | 'archive_full')}
          >
            <option value="archive_substitute">Temporary Activation Substitution (blocks.b.out)</option>
            <option value="archive_restore">Persistent Block Parameter Restoration (α interpolation)</option>
            <option value="archive_full">Full Parameter Restoration (copy all from U)</option>
          </select>
        </label>

        {operation !== 'archive_full' && (
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            Target Block (0 .. {maxBlock})
            <select value={block} onChange={(e) => setBlock(Number(e.target.value))} data-testid="branch-block-select">
              {Array.from({ length: maxBlock + 1 }, (_, i) => (
                <option key={i} value={i}>blocks.{i}</option>
              ))}
            </select>
          </label>
        )}

        {operation === 'archive_restore' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <span>Restoration Strength α</span>
            <div style={{ display: 'flex', gap: 6 }}>
              {ALPHAS.map((a) => (
                <button
                  key={a}
                  className={alpha === a ? 'primary' : ''}
                  onClick={() => setAlpha(a)}
                >
                  {a}
                </button>
              ))}
            </div>
          </div>
        )}

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          Preview Prompt
          <input
            value={previewPrompt}
            onChange={(e) => setPreviewPrompt(e.target.value)}
            placeholder="e.g. what is amber record 17"
            className="mono"
          />
        </label>

        {isReadOnlyParent && (
          <div style={{ padding: 8, background: 'rgba(245,158,11,0.12)', border: '1px solid rgba(245,158,11,0.4)', borderRadius: 6, fontSize: 11, color: '#fde68a' }}>
            Selected model (<code>{parentModel?.architecture}</code>) is <strong>Read-Only</strong>. Parameter restoration branches are restricted to <code>archive-v1</code>; use the <strong>ON/OFF Power Switches</strong> for live circuit bypasses.
          </div>
        )}

        {isPaused ? (
          <div style={{ padding: 8, background: 'rgba(245,158,11,0.12)', border: '1px solid rgba(245,158,11,0.4)', borderRadius: 6 }}>
            <div style={{ fontSize: 11, color: '#fde68a', marginBottom: 6 }}>
              A run is currently paused. Branching requires cancelling the paused run first (your draft above is preserved).
            </div>
            <button
              className="warn"
              data-testid="btn-cancel-and-replay"
              disabled={busy}
              onClick={() =>
                void cancelAndReplayInBranch({
                  parent: parentId,
                  reference: referenceId,
                  operation,
                  block,
                  alpha,
                  preview_prompt: previewPrompt,
                })
              }
            >
              <Play size={12} /> Cancel and replay in branch
            </button>
          </div>
        ) : (
          <button
            className="primary"
            data-testid="btn-build-branch"
            disabled={busy || activeRun || !parentId || !referenceId || isReadOnlyParent}
            onClick={() => void handleBuildPreview()}
          >
            {busy ? 'Staging Branch...' : 'Build & Preview Branch'}
          </button>
        )}

        {latestBranch && (
          <div className="cockpit-card" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="mono" style={{ fontWeight: 700 }}>{latestBranch.id}</span>
              <span className={`pill ${latestBranch.state === 'ready' ? 'ok' : latestBranch.state === 'failed' ? 'danger' : 'accent'}`}>
                {latestBranch.state}
              </span>
            </div>

            {latestBranch.diff?.error && (
              <div style={{ color: '#fca5a5', fontSize: 11 }}>{latestBranch.diff.error}</div>
            )}

            {latestBranch.state === 'ready' && latestBranch.diff && (
              <>
                <div className="stat-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
                  <div className="stat-box">
                    <div className="stat-label">Changed Tensors</div>
                    <div className="stat-val">{latestBranch.diff.changed_tensors ?? 0}</div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">Total Delta L2</div>
                    <div className="stat-val">{(latestBranch.diff.total_delta_norm ?? 0).toFixed(4)}</div>
                  </div>
                </div>

                {latestBranch.diff.preview_outputs && (
                  <div style={{ fontSize: 12, padding: 6, background: 'var(--bg-panel)', borderRadius: 4 }}>
                    <div className="muted" style={{ fontSize: 10 }}>Preview on &quot;{latestBranch.diff.preview_outputs.prompt}&quot;</div>
                    <div className="mono" style={{ marginTop: 4 }}>
                      Original: <strong>{latestBranch.diff.preview_outputs.original_token}</strong> → Edited:{' '}
                      <strong style={{ color: '#86efac' }}>{latestBranch.diff.preview_outputs.edited_token}</strong>
                    </div>
                  </div>
                )}

                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    onClick={() => {
                      setBranchDrawerOpen(false)
                      void startRun({
                        prompt: previewPrompt || prompt,
                        branchId: latestBranch.id,
                      })
                    }}
                  >
                    <Play size={12} /> Replay in Debugger
                  </button>

                  <button
                    className="primary"
                    data-testid="btn-save-branch"
                    disabled={busy || !latestBranch.diff.save_allowed || Boolean(latestBranch.result)}
                    onClick={() => void handleSave()}
                    title={
                      latestBranch.diff.save_allowed
                        ? 'Publish immutable checkpoint to workspace/models'
                        : 'Save disabled for runtime-only activation substitution'
                    }
                  >
                    <Save size={12} />
                    {latestBranch.result ? 'Saved' : 'Save Checkpoint'}
                  </button>

                  <button
                    onClick={() => void rollbackToModel(latestBranch.parent)}
                    title="Switch active model back to original verified parent"
                  >
                    <RotateCcw size={12} /> Rollback
                  </button>
                </div>

                {latestBranch.diff.tensor_diffs && Object.keys(latestBranch.diff.tensor_diffs).length > 0 && (
                  <div style={{ maxHeight: 160, overflowY: 'auto' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Tensor</th>
                          <th>Δ L2</th>
                          <th>Max |Δ|</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(latestBranch.diff.tensor_diffs).map(([name, info]) => (
                          <tr key={name}>
                            <td className="mono" style={{ fontSize: 10 }}>{name}</td>
                            <td className="mono" style={{ fontSize: 10 }}>{info.delta_norm.toFixed(4)}</td>
                            <td className="mono" style={{ fontSize: 10 }}>{info.max_abs_diff.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
