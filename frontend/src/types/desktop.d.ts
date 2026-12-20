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

export interface RexDBGDesktopBridge {
  isDesktop: boolean
  getInfo: () => Promise<{
    workspace: string
    port: number
    packaged: boolean
    version: string
  }>
  selectWorkspaceFolder: () => Promise<{ switched: boolean; workspace?: string }>
  importCheckpointFolder: () => Promise<{
    imported: boolean
    candidateId?: string
    error?: string
  }>
  selectExportModelFolder: (suggestedName: string) => Promise<{
    chosen: boolean
    outputDir?: string
  }>
  onModelImported?: (handler: (candidateId: string) => void) => () => void
  onMenuAction: (handler: (action: DesktopMenuAction) => void) => () => void
}

declare global {
  interface Window {
    rexdbgDesktop?: RexDBGDesktopBridge
  }
}
