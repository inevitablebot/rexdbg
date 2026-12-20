declare module '@dagrejs/dagre' {
  namespace dagre {
    namespace graphlib {
      class Graph {
        setDefaultEdgeLabel(fn: () => Record<string, unknown>): void
        setGraph(opts: { rankdir?: string; nodesep?: number; ranksep?: number }): void
        setNode(id: string, data: { width: number; height: number }): void
        setEdge(src: string, dst: string): void
        node(id: string): { x: number; y: number } | undefined
      }
    }
    function layout(graph: graphlib.Graph): void
  }
  export default dagre
}
