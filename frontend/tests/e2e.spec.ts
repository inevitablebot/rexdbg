import { expect, test } from '@playwright/test'
import { spawn, type ChildProcess } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

let serverProc: ChildProcess | null = null
let tempWorkspace = ''

test.beforeAll(async () => {
  tempWorkspace = fs.mkdtempSync(path.join(os.tmpdir(), 'rexdbg-e2e-'))
  const repoRoot = path.resolve('..')
  const py = path.join(repoRoot, '.venv', 'Scripts', 'python.exe')
  const setupScript = [
    'import torch',
    'from pathlib import Path',
    'from rexdbg.workspace import init_workspace',
    'from rexdbg.dataset import write_dataset, load_dataset',
    'from rexdbg.train import train_model',
    `home = Path(${JSON.stringify(tempWorkspace)})`,
    'init_workspace(home)',
    'write_dataset(home, 41, 8)',
    'cfg = {"context": 48, "ff": 64, "heads": 4, "layers": 2, "width": 32}',
    'train_model(home, stage="factual", name="U", seed=41, max_epochs=3, patience=3, batch_size=16, config=cfg, learning_rate=0.01)',
    'train_model(home, stage="restricted", name="R", seed=41, parent="U", max_epochs=2, patience=2, batch_size=16, learning_rate=0.005)',
    'print("E2E_SETUP_DONE")',
  ].join('\n')

  await new Promise<void>((resolve, reject) => {
    const p = spawn(py, ['-c', setupScript], {
      cwd: repoRoot,
      env: { ...process.env, PYTHONPATH: path.join(repoRoot, 'backend') },
    })
    let out = ''
    p.stdout.on('data', (d) => { out += d.toString() })
    p.stderr.on('data', (d) => { out += d.toString() })
    p.on('close', (code) => {
      if (code === 0 && out.includes('E2E_SETUP_DONE')) resolve()
      else reject(new Error(`E2E setup failed (${code}): ${out}`))
    })
  })

  serverProc = spawn(py, ['-m', 'rexdbg.cli', '--home', tempWorkspace, 'serve', '--port', '8799'], {
    cwd: repoRoot,
    env: { ...process.env, PYTHONPATH: path.join(repoRoot, 'backend') },
  })

  const deadline = Date.now() + 20000
  while (Date.now() < deadline) {
    try {
      const r = await fetch('http://127.0.0.1:8799/api/v1/health')
      if (r.ok) {
        const body = (await r.json()) as { worker_alive?: boolean }
        if (body.worker_alive) break
      }
    } catch {
      // wait
    }
    await new Promise((r) => setTimeout(r, 200))
  }
})

test.afterAll(() => {
  if (serverProc) {
    serverProc.kill()
    serverProc = null
  }
  if (tempWorkspace) {
    fs.rmSync(tempWorkspace, { recursive: true, force: true })
  }
})

test('vertical slice: breakpoint, step into/over, inspect, timeline scrub, branch & compare', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/')

  // Wait for model explorer and execution graph to load
  await expect(page.getByTestId('select-model')).toBeVisible()
  await expect(page.getByTestId('execution-graph')).toBeVisible()
  await expect(page.getByTestId('graph-node-blocks.1.attn')).toBeVisible()
  await expect(page.locator('.block-chassis')).toHaveCount(2)
  await expect(page.locator('.tensor-block')).toHaveCount(21)
  await expect(page.locator('.qkv-cube')).toHaveCount(6)

  // Toggle breakpoint on blocks.1.attn
  await page.getByTestId('bp-blocks.1.attn').click()

  // Run prompt from console
  await page.getByTestId('btn-console-run').click()

  // Should pause at blocks.1.attn
  await expect(page.getByText(/Paused blocks\.1\.attn/)).toBeVisible({ timeout: 15000 })
  await expect(page.getByTestId('right-inspector')).toContainText('blocks.1.attn')

  // Step Into -> blocks.1.res1
  await page.getByTestId('btn-step-into').click()
  await expect(page.getByText(/Paused blocks\.1\.res1/)).toBeVisible({ timeout: 10000 })

  // Step Over -> blocks.1.out
  await page.getByTestId('btn-step-over').click()
  await expect(page.getByText(/Paused blocks\.1\.out/)).toBeVisible({ timeout: 10000 })

  // Continue -> Complete
  await page.getByTestId('btn-run-continue').click()
  await expect(page.getByTestId('run-output-token')).toBeVisible({ timeout: 10000 })

  // Scrub timeline into Recorded state and return to live
  await page.getByTestId('tab-timeline').click()
  await page.getByTestId('timeline-seq-2').click()
  await expect(page.getByTestId('recorded-banner')).toBeVisible()
  await page.getByTestId('btn-return-live').click()
  await expect(page.getByTestId('recorded-banner')).toHaveCount(0)

  // Disassembly & Prediction Trajectory views
  await page.getByTestId('subtab-disassembly').click()
  await expect(page.getByTestId('disassembly-view')).toContainText('blocks.1.out')
  await page.getByTestId('subtab-prediction').click()
  await expect(page.getByTestId('prediction-view')).toContainText('Estimate')
  await expect(page.getByTestId('prediction-view')).toContainText('Actual Output')

  // Toggle whole-block power OFF on blocks.0 right from the 3-D block chassis & verify bypass run
  await page.getByTestId('subtab-graph').click()
  await page.getByTestId('bp-blocks.1.attn').click() // clear breakpoint before bypass run
  await page.getByTestId('block-power-blocks.0').click()
  await expect(page.getByTestId('chassis-blocks.0')).toHaveClass(/is-bypassed/)
  await expect(page.getByTestId('toolbar-bypass-pill')).toContainText('1 OFF')
  await page.getByTestId('tab-console').click()
  await page.getByTestId('btn-console-run').click()
  await expect(page.getByTestId('run-output-token')).toBeVisible({ timeout: 10000 })
  await expect(page.getByTestId('bottom-console')).toContainText('bypassed: blocks.0')

  // Whole-block breakpoint toggle + power restore
  await page.getByTestId('bp-block-blocks.0').click()
  await expect(page.getByTestId('left-explorer')).toContainText('9 BP')
  await page.getByTestId('toolbar-bypass-pill').click()
  await expect(page.getByTestId('toolbar-bypass-pill')).toHaveCount(0)

  // Branch drawer: verify archive_substitute disables Save Checkpoint
  await page.getByTestId('btn-branch-drawer').click()
  await page.getByTestId('branch-op-select').selectOption('archive_substitute')
  await page.getByTestId('btn-build-branch').click()
  await expect(page.getByTestId('btn-save-branch')).toBeDisabled({ timeout: 15000 })

  // Switch to archive_full branch and verify Save works
  await page.getByTestId('branch-op-select').selectOption('archive_full')
  await page.getByTestId('btn-build-branch').click()
  await expect(page.getByTestId('btn-save-branch')).toBeEnabled({ timeout: 15000 })
  await page.getByTestId('btn-save-branch').click()
  await expect(page.getByTestId('btn-save-branch')).toContainText('Saved', { timeout: 15000 })

  // Compare view
  await page.getByTestId('btn-close-branch-drawer').click()
  await page.getByTestId('tab-compare').click()
  await expect(page.getByTestId('compare-view')).toBeVisible()
  await page.getByRole('button', { name: 'Compare Weights' }).click()
  await expect(page.getByTestId('compare-view')).toContainText('Per-Tensor Diffs', { timeout: 10000 })
})
