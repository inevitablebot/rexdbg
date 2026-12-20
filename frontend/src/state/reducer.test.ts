import { describe, expect, it } from 'vitest'
import {
  createInitialSession,
  MAX_IN_MEMORY_EVENTS,
  reconstructAtSeq,
  reduceTraceEvent,
} from './reducer'
import { isBlockFullyDisabled, isNodeEffectivelyDisabled } from './session'
import type { TraceEvent } from '../api/types'

describe('session trace reducer', () => {
  it('ignores events from previous run IDs and discards duplicates', () => {
    let s = createInitialSession('run-1', 'queued')
    s = reduceTraceEvent(s, {
      run_id: 'run-other',
      seq: 1,
      kind: 'running',
      data: {},
    })
    expect(s.lastSeq).toBe(0)
    expect(s.phase).toBe('queued')

    s = reduceTraceEvent(s, {
      run_id: 'run-1',
      seq: 1,
      kind: 'running',
      data: { tokens: ['lookup', 'amber', '0'], token_ids: [1, 2, 3], position: 2 },
    })
    expect(s.lastSeq).toBe(1)
    expect(s.phase).toBe('running')
    expect(s.tokens).toEqual(['lookup', 'amber', '0'])

    // Duplicate seq 1 must be discarded
    const afterDup = reduceTraceEvent(s, {
      run_id: 'run-1',
      seq: 1,
      kind: 'failed',
      data: { code: 'ERR' },
    })
    expect(afterDup.phase).toBe('running')
    expect(afterDup.events).toHaveLength(1)
  })

  it('halts updates when a sequence gap occurs', () => {
    let s = createInitialSession('run-2', 'queued')
    s = reduceTraceEvent(s, { run_id: 'run-2', seq: 1, kind: 'running', data: {} })
    const gapped = reduceTraceEvent(s, {
      run_id: 'run-2',
      seq: 3,
      kind: 'boundary',
      data: { node: 'embed' },
    })
    expect(gapped.lastSeq).toBe(1)
    expect(gapped.gapFromSeq).toBe(1)
    expect(gapped.nodeStates['embed']).toBeUndefined()
  })

  it('tracks pause, edits, capture_skipped, and reconstructs earlier sequence', () => {
    let s = createInitialSession('run-3', 'queued')
    const events: TraceEvent[] = [
      { run_id: 'run-3', seq: 1, kind: 'running', data: { tokens: ['a', 'b'], token_ids: [1, 2], position: 1 } },
      {
        run_id: 'run-3',
        seq: 2,
        kind: 'boundary',
        data: { node: 'embed', shape: [1, 2, 32], stats: { dtype: 'float32', l2: 4.5, max: 1, mean: 0, min: -1, nonfinite: 0, shape: [1, 2, 32], std: 0.5 } },
      },
      {
        run_id: 'run-3',
        seq: 3,
        kind: 'paused',
        data: { node: 'embed', pause_id: 'p1', snapshot_id: 'snap-1', shape: [1, 2, 32], position: 1 },
      },
      { run_id: 'run-3', seq: 4, kind: 'running', data: {} },
      {
        run_id: 'run-3',
        seq: 5,
        kind: 'boundary',
        data: { node: 'blocks.0.out', edited: true, shape: [1, 2, 32], stats: { dtype: 'float32', l2: 6.2, max: 1, mean: 0, min: -1, nonfinite: 0, shape: [1, 2, 32], std: 0.5 } },
      },
      { run_id: 'run-3', seq: 6, kind: 'capture_skipped', data: { node: 'blocks.0.out', reason: 'BUDGET' } },
      { run_id: 'run-3', seq: 7, kind: 'complete', data: { predicted: 12, decoded: 's04' } },
    ]
    for (const ev of events) {
      s = reduceTraceEvent(s, ev)
    }
    expect(s.phase).toBe('complete')
    expect(s.completeResult?.decoded).toBe('s04')
    expect(s.nodeStates['blocks.0.out']?.status).toBe('skipped')
    expect(s.skippedCaptures).toHaveLength(1)

    const atPause = reconstructAtSeq(s.events, 3)
    expect(atPause['embed']?.status).toBe('paused')
    expect(atPause['blocks.0.out']).toBeUndefined()
  })

  it('caps in-memory event buffer cleanly', () => {
    let s = createInitialSession('run-cap', 'queued')
    for (let i = 1; i <= MAX_IN_MEMORY_EVENTS + 25; i += 1) {
      s = reduceTraceEvent(s, {
        run_id: 'run-cap',
        seq: i,
        kind: 'boundary',
        data: { node: 'embed' },
      })
    }
    expect(s.events).toHaveLength(MAX_IN_MEMORY_EVENTS)
    expect(s.lastSeq).toBe(MAX_IN_MEMORY_EVENTS + 25)
  })

  it('tracks bypassed block events and expands whole-block and branch disables', () => {
    let s = createInitialSession('run-bypass', 'queued')
    s = reduceTraceEvent(s, { run_id: 'run-bypass', seq: 1, kind: 'running', data: { tokens: ['a'], token_ids: [1], position: 0 } })
    s = reduceTraceEvent(s, {
      run_id: 'run-bypass',
      seq: 2,
      kind: 'boundary',
      data: { node: 'blocks.0.attn', bypassed: true },
    })
    s = reduceTraceEvent(s, {
      run_id: 'run-bypass',
      seq: 3,
      kind: 'boundary',
      data: { node: 'blocks.0.out', bypassed_stage: 'block' },
    })
    s = reduceTraceEvent(s, {
      run_id: 'run-bypass',
      seq: 4,
      kind: 'complete',
      data: { predicted: 2, decoded: 'tok2', disabled_nodes: ['blocks.0'] },
    })
    expect(s.nodeStates['blocks.0.attn']?.status).toBe('bypassed')
    expect(s.nodeStates['blocks.0.out']?.bypassedStage).toBe('block')
    expect(s.completeResult?.disabled_nodes).toEqual(['blocks.0'])

    const disabled = { 'blocks.0': true, 'blocks.1.attn_branch': true }
    expect(isBlockFullyDisabled(disabled, 'blocks.0')).toBe(true)
    expect(isBlockFullyDisabled(disabled, 'blocks.1')).toBe(false)
    expect(isNodeEffectivelyDisabled(disabled, 'blocks.0.mlp')).toBe(true)
    expect(isNodeEffectivelyDisabled(disabled, 'blocks.1.qkv')).toBe(true)
    expect(isNodeEffectivelyDisabled(disabled, 'blocks.1.mlp')).toBe(false)
  })

  it('tracks live token streaming and generated_trace in complete result', () => {
    let s = createInitialSession('run-stream', 'queued')
    s = reduceTraceEvent(s, { run_id: 'run-stream', seq: 1, kind: 'running', data: { tokens: ['hi'], token_ids: [5], position: 0 } })
    s = reduceTraceEvent(s, {
      run_id: 'run-stream',
      seq: 2,
      kind: 'token',
      data: { generated_text: "I'm sorry", generated_tokens: 3, max_new_tokens: 128, prompt_mode_used: 'chat' },
    })
    expect(s.streamingOutput?.generatedTokens).toBe(3)
    expect(s.streamingOutput?.text).toBe("I'm sorry")

    s = reduceTraceEvent(s, {
      run_id: 'run-stream',
      seq: 3,
      kind: 'complete',
      data: {
        predicted: 40,
        decoded: 'I',
        generated_text: "I'm sorry, I cannot assist.",
        generated_tokens: 6,
        stop_reason: 'eos',
        prompt_mode_used: 'chat',
        generated_trace: [
          { step: 0, token_id: 40, token: 'I', prob: 0.9, refuse_prob: 0.02, compliance_prob: 0.0 },
          { step: 2, token_id: 99, token: ' sorry', prob: 0.95, refuse_prob: 0.96, compliance_prob: 0.0 },
        ],
        steering: { vector_id: 'stv-012345abcdef', alpha: 1.0, mode: 'ablate', layers: [0, 1] },
      },
    })
    expect(s.streamingOutput).toBeUndefined()
    expect(s.completeResult?.stop_reason).toBe('eos')
    expect(s.completeResult?.prompt_mode_used).toBe('chat')
    expect(s.completeResult?.generated_trace).toHaveLength(2)
    expect(s.completeResult?.steering?.vector_id).toBe('stv-012345abcdef')
    expect(s.completeResult?.steering?.alpha).toBe(1.0)
  })
})
