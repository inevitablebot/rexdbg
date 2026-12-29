import { app, BrowserWindow, dialog, ipcMain, Menu, session } from 'electron'
import { spawn, type ChildProcess } from 'node:child_process'
import fs from 'node:fs'
import net from 'node:net'
import path from 'node:path'

let mainWindow: BrowserWindow | null = null
let backendProc: ChildProcess | null = null
let activePort = 0
let activeWorkspace = ''
let isQuitting = false

const WORKSPACE_ARTIFACTS = new Set([
  'datasets',
  'exports',
  'models',
  'runs',
  'staging',
  'steering',
  'config.toml',
  'rexdbg.sqlite',
  'rexdbg.sqlite-shm',
  'rexdbg.sqlite-wal',
  'neurodbg.sqlite',
  'neurodbg.sqlite-shm',
  'neurodbg.sqlite-wal',
])

function isModelCheckpointDir(dir: string): boolean {
  try {
    const entries = fs.readdirSync(dir)
    const hasWeights = entries.some((name) => name.endsWith('.safetensors'))
    const hasCfg = entries.includes('config.json') || entries.includes('manifest.json')
    return hasWeights && hasCfg
  } catch {
    return false
  }
}

function getRepoRoot(): string {
  // In dev: desktop/dist/main.js -> ../../
  return path.resolve(__dirname, '..', '..')
}

function getPackagedRepoRoot(): string | null {
  if (!app.isPackaged) return getRepoRoot()
  const candidate = path.resolve(path.dirname(app.getPath('exe')), '..', '..', '..')
  if (fs.existsSync(path.join(candidate, 'workspace', 'models'))) {
    return candidate
  }
  return null
}

function hasRegisteredModels(wsDir: string): boolean {
  const modelsDir = path.join(wsDir, 'models')
  if (!fs.existsSync(modelsDir)) return false
  try {
    return fs.readdirSync(modelsDir, { withFileTypes: true }).some(
      (d) => d.isDirectory() && d.name !== 'inbox' && !d.name.startsWith('.tmp-'),
    )
  } catch {
    return false
  }
}

function resolveDefaultWorkspace(): string {
  if (process.env.REXDBG_HOME) {
    return path.resolve(process.env.REXDBG_HOME)
  }
  if (process.env.NEURODBG_HOME) {
    return path.resolve(process.env.NEURODBG_HOME)
  }
  const repoWs = path.join(getRepoRoot(), 'workspace')
  if (!app.isPackaged && fs.existsSync(repoWs)) {
    return repoWs
  }
  const portableWs = path.join(path.dirname(app.getPath('exe')), 'workspace')
  if (app.isPackaged && fs.existsSync(portableWs)) {
    return portableWs
  }
  const pkgRepoRoot = getPackagedRepoRoot()
  if (pkgRepoRoot && fs.existsSync(path.join(pkgRepoRoot, 'workspace', 'models'))) {
    return path.join(pkgRepoRoot, 'workspace')
  }
  const userWs = path.join(app.getPath('userData'), 'workspace')
  fs.mkdirSync(userWs, { recursive: true })
  const seedWs = path.join(process.resourcesPath, 'seed-workspace')
  if (app.isPackaged && fs.existsSync(seedWs) && !hasRegisteredModels(userWs)) {
    fs.cpSync(seedWs, userWs, { recursive: true, force: false })
  }
  return userWs
}

async function linkOrCopyDir(srcDir: string, destDir: string): Promise<void> {
  await fs.promises.mkdir(destDir, { recursive: true })
  const entries = await fs.promises.readdir(srcDir, { withFileTypes: true })
  for (const entry of entries) {
    if (entry.name.startsWith('.') || WORKSPACE_ARTIFACTS.has(entry.name)) continue
    const srcPath = path.join(srcDir, entry.name)
    const dstPath = path.join(destDir, entry.name)
    if (entry.isSymbolicLink()) continue
    if (entry.isDirectory()) {
      await linkOrCopyDir(srcPath, dstPath)
    } else if (entry.isFile()) {
      try {
        await fs.promises.link(srcPath, dstPath)
      } catch {
        await fs.promises.copyFile(srcPath, dstPath)
      }
    }
  }
}

function allocatePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer()
    srv.unref()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      if (!addr || typeof addr === 'string') {
        srv.close()
        reject(new Error('Failed to bind ephemeral loopback port'))
        return
      }
      const { port } = addr
      srv.close(() => resolve(port))
    })
  })
}

function resolveBackendLauncher(): {
  command: string
  argsPrefix: string[]
  cwd: string
  env: NodeJS.ProcessEnv
  legacyServer?: boolean
} {
  if (app.isPackaged) {
    const resDir = process.resourcesPath
    const bundledExe = path.join(resDir, 'rexdbg-server', 'rexdbg-server.exe')
    const legacyBundledExe = path.join(resDir, 'neurodbg-server', 'neurodbg-server.exe')
    const frontendDist = path.join(resDir, 'frontend', 'dist')
    if (fs.existsSync(bundledExe)) {
      return {
        command: bundledExe,
        argsPrefix: [],
        cwd: resDir,
        env: {
          ...process.env,
          REXDBG_FRONTEND_DIR: frontendDist,
        },
      }
    }
    if (fs.existsSync(legacyBundledExe)) {
      return {
        command: legacyBundledExe,
        argsPrefix: [],
        cwd: resDir,
        legacyServer: true,
        env: {
          ...process.env,
          REXDBG_FRONTEND_DIR: frontendDist,
          NEURODBG_FRONTEND_DIR: frontendDist,
        },
      }
    }
    const backendSrc = path.join(resDir, 'backend')
    const venvPy = process.env.REXDBG_PYTHON || process.env.NEURODBG_PYTHON || 'python'
    return {
      command: venvPy,
      argsPrefix: ['-m', 'rexdbg.cli'],
      cwd: resDir,
      env: {
        ...process.env,
        PYTHONPATH: backendSrc,
        REXDBG_FRONTEND_DIR: frontendDist,
      },
    }
  }

  const repoRoot = getRepoRoot()
  const bundledDevExe = path.join(repoRoot, 'desktop', 'resources', 'rexdbg-server', 'rexdbg-server.exe')
  const legacyDevExe = path.join(repoRoot, 'desktop', 'resources', 'neurodbg-server', 'neurodbg-server.exe')
  const frontendDist = path.join(repoRoot, 'frontend', 'dist')
  const venvPy = path.join(repoRoot, '.venv', 'Scripts', 'python.exe')
  if (fs.existsSync(venvPy)) {
    return {
      command: venvPy,
      argsPrefix: ['-m', 'rexdbg.cli'],
      cwd: repoRoot,
      env: {
        ...process.env,
        PYTHONPATH: path.join(repoRoot, 'backend'),
        REXDBG_FRONTEND_DIR: frontendDist,
      },
    }
  }
  if (fs.existsSync(bundledDevExe)) {
    return {
      command: bundledDevExe,
      argsPrefix: [],
      cwd: repoRoot,
      env: {
        ...process.env,
        REXDBG_FRONTEND_DIR: frontendDist,
      },
    }
  }
  if (fs.existsSync(legacyDevExe)) {
    return {
      command: legacyDevExe,
      argsPrefix: [],
      cwd: repoRoot,
      legacyServer: true,
      env: {
        ...process.env,
        REXDBG_FRONTEND_DIR: frontendDist,
        NEURODBG_FRONTEND_DIR: frontendDist,
      },
    }
  }
  throw new Error('Could not locate Python .venv or bundled RexDBG backend server.')
}

async function stopBackend(): Promise<void> {
  if (!backendProc || backendProc.killed) {
    backendProc = null
    return
  }
  const pid = backendProc.pid
  backendProc = null
  if (!pid) return

  if (process.platform === 'win32') {
    await new Promise<void>((resolve) => {
      const killer = spawn('taskkill', ['/pid', String(pid), '/T', '/F'], {
        windowsHide: true,
      })
      killer.on('close', () => resolve())
      killer.on('error', () => resolve())
    })
  } else {
    try {
      process.kill(pid, 'SIGTERM')
    } catch {
      // ignore
    }
  }
}

async function startBackend(workspaceDir: string): Promise<number> {
  await stopBackend()
  activeWorkspace = workspaceDir
  fs.mkdirSync(workspaceDir, { recursive: true })
  const port = await allocatePort()
  activePort = port

  const launcher = resolveBackendLauncher()
  const args = [
    ...launcher.argsPrefix,
    '--home',
    workspaceDir,
    'serve',
    '--port',
    String(port),
  ]

  let logs = ''
  const proc = spawn(launcher.command, args, {
    cwd: launcher.cwd,
    env: {
      ...launcher.env,
      REXDBG_ALLOW_CUSTOM_EXPORT_DIRS: '1',
      REXDBG_HOME: workspaceDir,
      ...(launcher.legacyServer
        ? {
            NEURODBG_ALLOW_CUSTOM_EXPORT_DIRS: '1',
            NEURODBG_HOME: workspaceDir,
          }
        : {}),
    },
    windowsHide: true,
  })
  backendProc = proc

  proc.stdout?.on('data', (chunk) => {
    logs += chunk.toString()
    if (logs.length > 8000) logs = logs.slice(-8000)
  })
  proc.stderr?.on('data', (chunk) => {
    logs += chunk.toString()
    if (logs.length > 8000) logs = logs.slice(-8000)
  })

  const deadline = Date.now() + 120000
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Backend exited unexpectedly (code ${proc.exitCode}):\n${logs}`)
    }
    try {
      const resp = await fetch(`http://127.0.0.1:${port}/api/v1/health`)
      if (resp.ok) {
        const data = (await resp.json()) as { worker_alive?: boolean }
        if (data.worker_alive) {
          return port
        }
      }
    } catch {
      // still booting
    }
    await new Promise((r) => setTimeout(r, 150))
  }
  throw new Error(`Timed out waiting for RexDBG backend on port ${port}.\n${logs}`)
}

function splashDataUrl(message: string): string {
  const html = `<!doctype html><html><body style="margin:0;background:#0a0e16;color:#e5ecf6;font-family:Segoe UI,sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;flex-direction:column;gap:12px;">
    <div style="font-size:22px;font-weight:700;color:#38bdf8;letter-spacing:0.04em;">RexDBG</div>
    <div style="font-size:13px;color:#8fa3bf;">${message}</div>
  </body></html>`
  return `data:text/html;charset=utf-8,${encodeURIComponent(html)}`
}

function sendMenuAction(action: string): void {
  mainWindow?.webContents.send('rexdbg:menu-action', action)
}

function buildAppMenu(): void {
  const template: Electron.MenuItemConstructorOptions[] = [
    {
      label: 'File',
      submenu: [
        {
          label: 'Open Workspace Folder...',
          accelerator: 'CmdOrCtrl+O',
          click: () => {
            void switchWorkspacePrompt()
          },
        },
        {
          label: 'Load / Import Model Folder...',
          accelerator: 'CmdOrCtrl+I',
          click: () => {
            void importCheckpointPrompt(true)
          },
        },
        { type: 'separator' },
        { role: 'quit', label: 'Exit' },
      ],
    },
    {
      label: 'Debug',
      submenu: [
        { label: 'Run / Continue', click: () => sendMenuAction('run-continue') },
        { label: 'Pause', click: () => sendMenuAction('pause') },
        { label: 'Step Over', click: () => sendMenuAction('step-over') },
        { label: 'Step Into', click: () => sendMenuAction('step-into') },
        { label: 'Cancel Run', click: () => sendMenuAction('cancel') },
        { type: 'separator' },
        { label: 'Toggle Breakpoint', click: () => sendMenuAction('toggle-bp') },
        { label: 'Open Branch Editor', click: () => sendMenuAction('open-branch') },
      ],
    },
    {
      label: 'View',
      submenu: [
        { label: 'Debugger Workspace', click: () => sendMenuAction('tab-debugger') },
        { label: 'Compare Models & Runs', click: () => sendMenuAction('tab-compare') },
        { label: 'Evaluate & Sweep', click: () => sendMenuAction('tab-evaluate') },
        { type: 'separator' },
        { role: 'reload' },
        { role: 'toggleDevTools' },
        { role: 'togglefullscreen' },
      ],
    },
  ]
  Menu.setApplicationMenu(Menu.buildFromTemplate(template))
}

async function importModelFolderIntoWorkspace(srcDir: string, notifyRenderer = false): Promise<{ imported: boolean; candidateId?: string; error?: string }> {
  const folderName = path.basename(srcDir).replace(/[^A-Za-z0-9._-]/g, '_')
  const inboxDest = path.join(activeWorkspace, 'models', 'inbox', folderName)
  try {
    await fs.promises.mkdir(path.dirname(inboxDest), { recursive: true })
    if (fs.existsSync(inboxDest)) {
      await fs.promises.rm(inboxDest, { recursive: true, force: true })
    }
    await linkOrCopyDir(srcDir, inboxDest)
    if (notifyRenderer) {
      mainWindow?.webContents.send('rexdbg:model-imported', folderName)
    }
    return { imported: true, candidateId: folderName }
  } catch (err) {
    return { imported: false, error: err instanceof Error ? err.message : 'Import failed' }
  }
}

async function switchWorkspacePrompt(): Promise<{ switched: boolean; workspace?: string }> {
  if (!mainWindow) return { switched: false }
  const picked = await dialog.showOpenDialog(mainWindow, {
    title: 'Select RexDBG Workspace Folder (NOT a model weights folder)',
    defaultPath: activeWorkspace,
    properties: ['openDirectory', 'createDirectory'],
  })
  if (picked.canceled || picked.filePaths.length === 0) {
    return { switched: false }
  }
  const chosen = picked.filePaths[0]
  if (isModelCheckpointDir(chosen)) {
    // Guard against selecting a model folder (e.g. models/gpt2-small) as an empty workspace
    await importModelFolderIntoWorkspace(chosen, true)
    return { switched: false }
  }
  await mainWindow.loadURL(splashDataUrl(`Switching workspace to ${chosen}...`))
  const port = await startBackend(chosen)
  await mainWindow.loadURL(`http://127.0.0.1:${port}/`)
  return { switched: true, workspace: chosen }
}

async function importCheckpointPrompt(fromMenu = false): Promise<{ imported: boolean; candidateId?: string; error?: string }> {
  if (!mainWindow) return { imported: false }
  const repoRoot = getPackagedRepoRoot()
  const repoModels = repoRoot ? path.join(repoRoot, 'models') : ''
  const defaultPath =
    repoModels && fs.existsSync(repoModels)
      ? repoModels
      : path.join(activeWorkspace, 'models', 'inbox')
  const picked = await dialog.showOpenDialog(mainWindow, {
    title: 'Select Model / Checkpoint Folder to Load',
    defaultPath: fs.existsSync(defaultPath) ? defaultPath : undefined,
    properties: ['openDirectory'],
  })
  if (picked.canceled || picked.filePaths.length === 0) {
    return { imported: false }
  }
  return importModelFolderIntoWorkspace(picked.filePaths[0], fromMenu)
}

async function selectExportModelFolderPrompt(suggestedName = 'modified-hf-model'): Promise<{
  chosen: boolean
  outputDir?: string
}> {
  if (!mainWindow) return { chosen: false }
  const repoRoot = getPackagedRepoRoot()
  const baseDir =
    repoRoot && fs.existsSync(path.join(repoRoot, 'models'))
      ? path.join(repoRoot, 'models')
      : path.join(activeWorkspace, 'exports')
  await fs.promises.mkdir(baseDir, { recursive: true }).catch(() => undefined)
  const cleanName = suggestedName.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'modified-hf-model'
  const picked = await dialog.showSaveDialog(mainWindow, {
    title: 'Export Modified HuggingFace Model Folder',
    defaultPath: path.join(baseDir, cleanName),
    buttonLabel: 'Export Here',
    properties: ['createDirectory', 'showOverwriteConfirmation'],
  })
  if (picked.canceled || !picked.filePath) {
    return { chosen: false }
  }
  return { chosen: true, outputDir: picked.filePath }
}

async function createMainWindow(): Promise<void> {
  const win = new BrowserWindow({
    width: 1480,
    height: 920,
    minWidth: 1024,
    minHeight: 700,
    title: 'RexDBG',
    backgroundColor: '#0a0e16',
    autoHideMenuBar: true,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  })
  mainWindow = win

  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  win.webContents.on('will-navigate', (event, targetUrl) => {
    try {
      const u = new URL(targetUrl)
      if (u.hostname !== '127.0.0.1' && u.hostname !== 'localhost' && targetUrl.startsWith('http')) {
        event.preventDefault()
      }
    } catch {
      event.preventDefault()
    }
  })

  // Handle evaluation ZIP downloads cleanly via native Save dialog
  session.defaultSession.on('will-download', (_event, item) => {
    const defaultPath = path.join(app.getPath('downloads'), item.getFilename())
    item.setSaveDialogOptions({
      title: 'Save Evaluation Export Bundle',
      defaultPath,
    })
  })

  win.once('ready-to-show', () => {
    win.show()
  })
  win.on('closed', () => {
    mainWindow = null
  })

  await win.loadURL(splashDataUrl('Starting local PyTorch debugger worker...'))

  const ws = resolveDefaultWorkspace()
  try {
    const port = await startBackend(ws)
    await win.loadURL(`http://127.0.0.1:${port}/`)
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    dialog.showErrorBox('RexDBG Backend Error', msg)
    app.quit()
  }
}

app.whenReady().then(async () => {
  buildAppMenu()

  ipcMain.handle('rexdbg:get-info', () => ({
    workspace: activeWorkspace,
    port: activePort,
    packaged: app.isPackaged,
    version: app.getVersion(),
  }))

  ipcMain.handle('rexdbg:select-workspace', () => switchWorkspacePrompt())
  ipcMain.handle('rexdbg:import-checkpoint', () => importCheckpointPrompt())
  ipcMain.handle('rexdbg:select-export-folder', (_event, suggestedName: string) =>
    selectExportModelFolderPrompt(suggestedName),
  )

  await createMainWindow()
})

app.on('before-quit', (event) => {
  if (!isQuitting) {
    isQuitting = true
    event.preventDefault()
    void stopBackend().finally(() => {
      app.quit()
    })
  }
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})
