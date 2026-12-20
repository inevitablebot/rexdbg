import { _electron as electron, expect, test } from '@playwright/test'
import path from 'node:path'
import fs from 'node:fs'

test('Electron desktop app boots backend, renders native window, and executes breakpoint trace', async () => {
  const repoRoot = path.resolve('..')
  const rexV3Exe = path.join(repoRoot, 'desktop', 'release-rexdbg', 'win-unpacked', 'RexDBG.exe')
  const rexExe = fs.existsSync(rexV3Exe)
    ? rexV3Exe
    : path.join(repoRoot, 'desktop', 'release', 'win-unpacked', 'RexDBG.exe')
  const legacyExe = path.join(repoRoot, 'desktop', 'release', 'win-unpacked', 'NeuroDBG.exe')
  const electronMain = path.join(repoRoot, 'desktop', 'dist', 'main.js')

  const usingLegacy = !fs.existsSync(rexExe) && fs.existsSync(legacyExe)
  const electronApp = fs.existsSync(rexExe)
    ? await electron.launch({
        executablePath: rexExe,
        env: { ...process.env, REXDBG_HOME: path.join(repoRoot, 'workspace') },
      })
    : usingLegacy
    ? await electron.launch({
        executablePath: legacyExe,
        env: {
          ...process.env,
          REXDBG_HOME: path.join(repoRoot, 'workspace'),
          NEURODBG_HOME: path.join(repoRoot, 'workspace'),
        },
      })
    : await electron.launch({
        args: [electronMain],
        env: { ...process.env, REXDBG_HOME: path.join(repoRoot, 'workspace') },
      })

  try {
    const window = await electronApp.firstWindow()
    await window.setViewportSize({ width: 1440, height: 900 })

    // Wait for backend worker boot and UI hydration inside the Electron window
    await expect(window.getByTestId('select-model')).toBeVisible({ timeout: 30000 })
    await expect(window.getByTestId('execution-graph')).toBeVisible({ timeout: 15000 })

    // Verify Electron preload desktop bridge is injected
    const isDesktop = await window.evaluate((legacy) => {
      const w = window as unknown as {
        rexdbgDesktop?: { isDesktop?: boolean }
        neurodbgDesktop?: { isDesktop?: boolean }
      }
      return Boolean(legacy ? w.neurodbgDesktop?.isDesktop : w.rexdbgDesktop?.isDesktop)
    }, usingLegacy)
    expect(isDesktop).toBe(true)

    // Verify full 4-block model graph (blocks.3.out present)
    await expect(window.getByTestId('graph-node-blocks.3.out')).toBeVisible()

    // Set breakpoint on blocks.1.attn and run prompt
    await window.getByTestId('bp-blocks.1.attn').click()
    await window.getByTestId('btn-console-run').click()

    await expect(window.getByText(/Paused blocks\.1\.attn/)).toBeVisible({ timeout: 15000 })
    await window.getByTestId('btn-step-into').click()
    await expect(window.getByText(/Paused blocks\.1\.res1/)).toBeVisible({ timeout: 10000 })
    await window.getByTestId('btn-run-continue').click()
    await expect(window.getByTestId('run-output-token')).toBeVisible({ timeout: 10000 })
  } finally {
    await electronApp.close()
  }
})
