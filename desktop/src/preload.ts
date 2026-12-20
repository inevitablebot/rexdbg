import { contextBridge, ipcRenderer } from 'electron'

export type DesktopMenuAction =
  | 'run-continue'
  | 'pause'
  | 'step-over'
  | 'step-into'
  | 'cancel'
  | 'toggle-bp'
  | 'open-branch'
  | 'tab-debugger'
  | 'tab-compare'
  | 'tab-evaluate'

contextBridge.exposeInMainWorld('rexdbgDesktop', {
  isDesktop: true,
  getInfo: () =>
    ipcRenderer.invoke('rexdbg:get-info') as Promise<{
      workspace: string
      port: number
      packaged: boolean
      version: string
    }>,
  selectWorkspaceFolder: () =>
    ipcRenderer.invoke('rexdbg:select-workspace') as Promise<{ switched: boolean; workspace?: string }>,
  importCheckpointFolder: () =>
    ipcRenderer.invoke('rexdbg:import-checkpoint') as Promise<{
      imported: boolean
      candidateId?: string
      error?: string
    }>,
  selectExportModelFolder: (suggestedName: string) =>
    ipcRenderer.invoke('rexdbg:select-export-folder', suggestedName) as Promise<{
      chosen: boolean
      outputDir?: string
    }>,
  onModelImported: (handler: (candidateId: string) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, candidateId: string) => {
      handler(candidateId)
    }
    ipcRenderer.on('rexdbg:model-imported', listener)
    return () => {
      ipcRenderer.removeListener('rexdbg:model-imported', listener)
    }
  },
  onMenuAction: (handler: (action: DesktopMenuAction) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, action: DesktopMenuAction) => {
      handler(action)
    }
    ipcRenderer.on('rexdbg:menu-action', listener)
    return () => {
      ipcRenderer.removeListener('rexdbg:menu-action', listener)
    }
  },
})
