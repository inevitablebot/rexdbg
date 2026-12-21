"""Zero-dependency pure-Python PDF 1.4 publication report generator with vector charts."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

PAGE_W = 612.0  # US Letter width (pt)
PAGE_H = 792.0  # US Letter height (pt)
MARGIN_X = 42.0
CONTENT_W = PAGE_W - 2 * MARGIN_X


def _pdf_escape(text: str) -> str:
    safe = str(text).encode("latin-1", "replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _clip(text: str, max_chars: int) -> str:
    s = str(text).replace("\r", " ").replace("\n", " ").strip()
    return s if len(s) <= max_chars else s[: max(1, max_chars - 1)] + "."


class _PDFCanvas:
    def __init__(self, title: str, subtitle: str = ""):
        self.title = title
        self.subtitle = subtitle
        self.pages: list[list[str]] = []
        self.ops: list[str] = []
        self.y = PAGE_H - 92.0
        self._new_page(first=True)

    def _new_page(self, *, first: bool = False) -> None:
        if self.ops:
            self.pages.append(self.ops)
        self.ops = []
        if first:
            # Editorial dark-slate hero banner
            self.rect(0, PAGE_H - 76, PAGE_W, 76, fill=(0.05, 0.09, 0.16))
            self.rect(0, PAGE_H - 79, PAGE_W, 3, fill=(0.22, 0.74, 0.97))
            self.text(MARGIN_X, PAGE_H - 36, "RexDBG  |  Research Report", font="F2", size=18, color=(0.94, 0.97, 1.0))
            self.text(MARGIN_X, PAGE_H - 54, _clip(self.title, 90), font="F1", size=11, color=(0.68, 0.78, 0.90))
            if self.subtitle:
                self.text(MARGIN_X, PAGE_H - 68, _clip(self.subtitle, 108), font="F3", size=8, color=(0.45, 0.65, 0.85))
            self.y = PAGE_H - 102.0
        else:
            self.rect(0, PAGE_H - 34, PAGE_W, 34, fill=(0.07, 0.11, 0.19))
            self.rect(0, PAGE_H - 35.5, PAGE_W, 1.5, fill=(0.22, 0.74, 0.97))
            self.text(MARGIN_X, PAGE_H - 22, _clip(f"RexDBG  ·  {self.title}", 95), font="F2", size=9, color=(0.86, 0.92, 0.98))
            self.y = PAGE_H - 56.0

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < 46.0:
            self._new_page(first=False)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        line_w: float = 0.6,
    ) -> None:
        if fill is not None:
            self.ops.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            self.ops.append(f"{line_w:.2f} w {stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re")
        if fill is not None and stroke is not None:
            self.ops.append("B")
        elif fill is not None:
            self.ops.append("f")
        elif stroke is not None:
            self.ops.append("S")

    def line(self, x1: float, y1: float, x2: float, y2: float, *, color=(0.75, 0.80, 0.86), width: float = 0.6) -> None:
        self.ops.append(f"{width:.2f} w {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def circle(self, cx: float, cy: float, r: float, *, fill=(0.22, 0.74, 0.97)) -> None:
        k = 0.55228475 * r
        self.ops.append(
            f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg "
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c f"
        )

    def text(self, x: float, y: float, s: str, *, font: str = "F1", size: float = 9.0, color=(0.10, 0.14, 0.22)) -> None:
        self.ops.append(
            f"BT /{font} {size:.1f} Tf {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"{x:.2f} {y:.2f} Td ({_pdf_escape(s)}) Tj ET"
        )

    def heading(self, title: str) -> None:
        self.ensure_space(32)
        self.y -= 8
        self.rect(MARGIN_X, self.y - 3, 3.5, 14, fill=(0.06, 0.56, 0.82))
        self.text(MARGIN_X + 10, self.y, title, font="F2", size=12, color=(0.06, 0.10, 0.18))
        self.line(MARGIN_X, self.y - 7, PAGE_W - MARGIN_X, self.y - 7, color=(0.82, 0.86, 0.91), width=0.6)
        self.y -= 21

    def paragraph(self, content: str, *, font: str = "F1", size: float = 8.6, wrap: int = 104, color=(0.18, 0.23, 0.32)) -> None:
        words = str(content).split()
        line_buf = ""
        lines: list[str] = []
        for w in words:
            if len(line_buf) + len(w) + 1 > wrap:
                lines.append(line_buf)
                line_buf = w
            else:
                line_buf = f"{line_buf} {w}".strip()
        if line_buf:
            lines.append(line_buf)
        for ln in lines:
            self.ensure_space(13)
            self.text(MARGIN_X, self.y, ln, font=font, size=size, color=color)
            self.y -= size + 3.2
        self.y -= 4

    def kpi_strip(self, items: list[tuple[str, str]]) -> None:
        if not items:
            return
        self.ensure_space(48)
        n = min(len(items), 5)
        gap = 8.0
        cw = (CONTENT_W - gap * (n - 1)) / n
        top_y = self.y
        for idx, (label, val) in enumerate(items[:n]):
            cx = MARGIN_X + idx * (cw + gap)
            self.rect(cx, top_y - 34, cw, 34, fill=(0.94, 0.96, 0.99), stroke=(0.80, 0.85, 0.92), line_w=0.6)
            self.text(cx + 8, top_y - 12, _clip(label, 22), font="F1", size=7.2, color=(0.35, 0.43, 0.55))
            self.text(cx + 8, top_y - 26, _clip(val, 18), font="F2", size=11.0, color=(0.05, 0.14, 0.28))
        self.y -= 46

    def table(self, headers: list[str], rows: list[list[str]], col_weights: list[float] | None = None) -> None:
        if not headers:
            return
        n = len(headers)
        weights = col_weights if (col_weights and len(col_weights) == n) else [1.0] * n
        wsum = sum(weights)
        widths = [(w / wsum) * CONTENT_W for w in weights]
        row_h = 15.0
        self.ensure_space(row_h * min(4, len(rows) + 1) + 8)

        # Header
        self.rect(MARGIN_X, self.y - row_h + 3, CONTENT_W, row_h, fill=(0.08, 0.13, 0.22))
        cx = MARGIN_X
        for i, h in enumerate(headers):
            max_c = max(6, int(widths[i] / 4.8))
            self.text(cx + 4, self.y - 7, _clip(h, max_c), font="F2", size=7.8, color=(0.95, 0.97, 1.0))
            cx += widths[i]
        self.y -= row_h

        for r_idx, row in enumerate(rows[:36]):
            if self.y - row_h < 48:
                self._new_page(first=False)
                self.rect(MARGIN_X, self.y - row_h + 3, CONTENT_W, row_h, fill=(0.08, 0.13, 0.22))
                cx = MARGIN_X
                for i, h in enumerate(headers):
                    max_c = max(6, int(widths[i] / 4.8))
                    self.text(cx + 4, self.y - 7, _clip(h, max_c), font="F2", size=7.8, color=(0.95, 0.97, 1.0))
                    cx += widths[i]
                self.y -= row_h
            bg = (0.96, 0.97, 0.99) if r_idx % 2 == 0 else (1.0, 1.0, 1.0)
            self.rect(MARGIN_X, self.y - row_h + 3, CONTENT_W, row_h, fill=bg, stroke=(0.88, 0.91, 0.95), line_w=0.35)
            cx = MARGIN_X
            for i in range(n):
                cell = row[i] if i < len(row) else ""
                max_c = max(6, int(widths[i] / 4.4))
                self.text(cx + 4, self.y - 7, _clip(cell, max_c), font="F3" if i == 0 else "F1", size=7.4, color=(0.14, 0.19, 0.28))
                cx += widths[i]
            self.y -= row_h
        self.y -= 10

    def line_chart(self, title: str, xs: list[str], series: list[tuple[str, list[float], tuple[float, float, float]]]) -> None:
        if not xs or not series:
            return
        chart_h = 115.0
        self.ensure_space(chart_h + 38)
        self.text(MARGIN_X, self.y, title, font="F2", size=9.0, color=(0.10, 0.16, 0.26))
        self.y -= 10
        x0 = MARGIN_X + 34
        y0 = self.y - chart_h
        w = CONTENT_W - 44
        self.rect(x0, y0, w, chart_h, fill=(0.97, 0.98, 1.0), stroke=(0.80, 0.85, 0.92), line_w=0.6)

        all_vals = [float(v) for _, ys, _ in series for v in ys]
        ymin = min(0.0, min(all_vals))
        ymax = max(all_vals)
        if abs(ymax - ymin) < 1e-9:
            ymax = ymin + 1.0

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = y0 + frac * chart_h
            self.line(x0, gy, x0 + w, gy, color=(0.88, 0.91, 0.95), width=0.4)
            gv = ymin + frac * (ymax - ymin)
            self.text(MARGIN_X, gy - 2.5, f"{gv:.2f}", font="F3", size=6.6, color=(0.35, 0.43, 0.54))

        n = len(xs)
        for s_idx, (name, ys, col) in enumerate(series):
            pts = []
            for i, val in enumerate(ys[:n]):
                px = x0 + (i / max(n - 1, 1)) * w
                py = y0 + ((float(val) - ymin) / (ymax - ymin)) * chart_h
                pts.append((px, py))
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                self.line(ax, ay, bx, by, color=col, width=1.6)
            for px, py in pts:
                self.circle(px, py, 2.0, fill=col)
            lx = x0 + s_idx * 120
            self.rect(lx, y0 - 15, 10, 4, fill=col)
            self.text(lx + 14, y0 - 15, _clip(name, 20), font="F1", size=7.2, color=(0.20, 0.26, 0.36))

        step = max(1, n // 8)
        for i in range(0, n, step):
            px = x0 + (i / max(n - 1, 1)) * w
            self.text(px - 6, y0 - 6.5, _clip(xs[i], 6), font="F3", size=6.2, color=(0.35, 0.43, 0.54))

        self.y = y0 - 26

    def heatmap(self, title: str, x_labels: list[str], y_labels: list[str], matrix: list[list[float]]) -> None:
        if not x_labels or not y_labels or not matrix:
            return
        rows = min(len(y_labels), 18)
        cols = min(len(x_labels), 18)
        ch = min(130.0, max(54.0, rows * 9.0))
        self.ensure_space(ch + 34)
        self.text(MARGIN_X, self.y, title, font="F2", size=9.0, color=(0.10, 0.16, 0.26))
        self.y -= 10
        x0 = MARGIN_X + 36
        y0 = self.y - ch
        w = CONTENT_W - 44
        cw = w / max(cols, 1)
        rh = ch / max(rows, 1)
        flat = [abs(float(v)) for r in matrix[:rows] for v in r[:cols]]
        vmax = max(flat) if flat else 1.0
        vmax = vmax if vmax > 1e-9 else 1.0

        for r in range(rows):
            for c in range(cols):
                val = float(matrix[r][c])
                t = max(-1.0, min(1.0, val / vmax))
                if t >= 0:
                    fill = (0.95 - 0.80 * t, 0.96 - 0.40 * t, 0.99 - 0.05 * t)
                else:
                    at = -t
                    fill = (0.98, 0.92 - 0.65 * at, 0.92 - 0.65 * at)
                self.rect(x0 + c * cw, y0 + (rows - 1 - r) * rh, cw, rh, fill=fill, stroke=(1.0, 1.0, 1.0), line_w=0.3)
            self.text(MARGIN_X, y0 + (rows - 1 - r) * rh + rh * 0.25, _clip(y_labels[r], 7), font="F3", size=6.2, color=(0.30, 0.36, 0.46))
        c_step = max(1, cols // 10)
        for c in range(0, cols, c_step):
            self.text(x0 + c * cw + 1, y0 - 8, _clip(x_labels[c], 6), font="F3", size=6.2, color=(0.30, 0.36, 0.46))
        self.y = y0 - 18

    def code_block(self, label: str, code: str) -> None:
        lines = [ln for ln in str(code).splitlines()][:28]
        if not lines:
            return
        needed = len(lines) * 9.5 + 24
        self.ensure_space(needed)
        self.text(MARGIN_X, self.y, label, font="F2", size=8.0, color=(0.22, 0.30, 0.42))
        self.y -= 8
        box_h = len(lines) * 9.2 + 10
        self.rect(MARGIN_X, self.y - box_h, CONTENT_W, box_h, fill=(0.95, 0.96, 0.98), stroke=(0.80, 0.85, 0.92), line_w=0.5)
        cy = self.y - 10
        for ln in lines:
            self.text(MARGIN_X + 6, cy, _clip(ln, 102), font="F3", size=6.8, color=(0.12, 0.16, 0.24))
            cy -= 9.2
        self.y -= box_h + 10

    def finalize(self) -> bytes:
        if self.ops:
            self.pages.append(self.ops)
            self.ops = []
        total = len(self.pages)
        for idx, pops in enumerate(self.pages, start=1):
            pops.append(f"0.50 w 0.82 0.86 0.91 RG {MARGIN_X:.2f} 32.0 m {PAGE_W - MARGIN_X:.2f} 32.0 l S")
            pops.append(
                f"BT /F1 7.2 Tf 0.42 0.48 0.58 rg {MARGIN_X:.2f} 20.0 Td "
                f"({_pdf_escape('Generated by RexDBG Offline Interpretability Workbench')}) Tj ET"
            )
            pops.append(
                f"BT /F3 7.2 Tf 0.42 0.48 0.58 rg {PAGE_W - MARGIN_X - 68:.2f} 20.0 Td "
                f"({_pdf_escape(f'Page {idx} of {total}')}) Tj ET"
            )

        # Assemble PDF 1.4 objects
        objects: list[bytes] = []

        def _add(obj: bytes) -> int:
            objects.append(obj)
            return len(objects)

        catalog_id = _add(b"")  # placeholder
        pages_id = _add(b"")    # placeholder
        f1_id = _add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        f2_id = _add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        f3_id = _add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")

        page_ids: list[int] = []
        for pops in self.pages:
            stream = "\n".join(pops).encode("latin-1", "replace")
            content_id = _add(f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream")
            page_id = _add(
                (
                    f"<< /Type /Page /Parent {pages_id} 0 R "
                    f"/MediaBox [0 0 {PAGE_W:.0f} {PAGE_H:.0f}] "
                    f"/Resources << /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R /F3 {f3_id} 0 R >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii")
            )
            page_ids.append(page_id)

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
        objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(obj)
            out.extend(b"\nendobj\n")

        xref_start = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
                f"startxref\n{xref_start}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(out)


def generate_pdf_report(
    *,
    title: str = "RexDBG Mechanistic Interpretability Report",
    model_name: str = "",
    sections: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> bytes:
    """Render structured RexDBG experiment JSON outputs into a multi-page vector PDF."""
    data = sections or {}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subtitle_parts = [p for p in [f"Model: {model_name}" if model_name else "", stamp] if p]
    if provenance:
        if provenance.get("torch"):
            subtitle_parts.append(f"PyTorch {provenance['torch']}")
        if provenance.get("git_sha"):
            subtitle_parts.append(f"git:{provenance['git_sha']}")
    pdf = _PDFCanvas(title, "  |  ".join(subtitle_parts))

    latex_appendix: list[tuple[str, str]] = []

    if data.get("parity"):
        par = data["parity"]
        summ = par.get("summary") or {}
        pdf.heading("1. Runtime vs. Baked Checkpoint Parity & Hardening")
        pdf.kpi_strip([
            ("Logit Cosine", f"{float(summ.get('mean_logit_cosine', 0)):.5f}"),
            ("KL (RT||Baked)", f"{float(summ.get('mean_kl_runtime_vs_baked', 0)):.5f}"),
            ("Top-1 Match", f"{float(summ.get('top1_match_rate', 0)) * 100:.1f}%"),
            ("Gen Exact Match", f"{float(summ.get('generation_exact_match_rate', 0)) * 100:.1f}%"),
        ])
        lmetrics = par.get("layer_metrics") or []
        if lmetrics:
            pdf.line_chart(
                "Per-Boundary Drift (L2 & Cosine)",
                [str(m.get("node", "")) for m in lmetrics],
                [
                    ("L2 Drift", [float(m.get("mean_l2_drift", 0)) for m in lmetrics], (0.06, 0.56, 0.82)),
                    ("Cosine", [float(m.get("mean_cosine", 0)) for m in lmetrics], (0.13, 0.77, 0.37)),
                ],
            )
        prows = par.get("prompts") or []
        if prows:
            pdf.table(
                ["Prompt", "RT Top-1", "Baked Top-1", "Cos", "KL", "First Div"],
                [
                    [
                        str(r.get("prompt", "")),
                        str(r.get("top1_runtime", "")),
                        str(r.get("top1_baked", "")),
                        f"{float(r.get('logit_cosine', 0)):.4f}",
                        f"{float(r.get('kl_runtime_vs_baked', 0)):.4f}",
                        str(r.get("first_divergence_node") or "none"),
                    ]
                    for r in prows
                ],
                col_weights=[3.0, 1.1, 1.1, 0.9, 0.9, 1.2],
            )
        if par.get("latex_row"):
            latex_appendix.append(("Parity LaTeX Row", str(par["latex_row"])))

    if data.get("patching"):
        ptc = data["patching"]
        cm = ptc.get("circuit_metrics") or {}
        pdf.heading("2. Causal Patching, Path Tracing & Minimal Circuit")
        pdf.kpi_strip([
            ("Granularity", str(ptc.get("granularity", "component"))),
            ("Faithfulness", f"{float(cm.get('faithfulness', 0)):.3f}"),
            ("Completeness Drop", f"{float(cm.get('completeness_drop', 0)):.3f}"),
            ("Minimality", f"{float(cm.get('minimality_share', 0)) * 100:.1f}%"),
        ])
        if ptc.get("matrix"):
            pdf.heatmap(
                f"Patching Effect Matrix ({ptc.get('ablation', '')}, {ptc.get('metric', '')})",
                [str(c) for c in (ptc.get("components") or [])],
                [f"L{l}" for l in (ptc.get("layers") or [])],
                ptc["matrix"],
            )
        hist = ptc.get("pruning_history") or []
        if len(hist) > 1:
            pdf.line_chart(
                "Automated Minimal-Circuit Pruning Trajectory",
                [f"s{h.get('step', i)}" for i, h in enumerate(hist)],
                [
                    ("Faithfulness", [float(h.get("faithfulness", 0)) for h in hist], (0.13, 0.77, 0.37)),
                    ("Minimality", [float(h.get("minimality_share", 0)) for h in hist], (0.65, 0.55, 0.98)),
                ],
            )
        edges = ptc.get("edges") or []
        if edges:
            pdf.table(
                ["Source Head", "Target", "Effect", "Direct"],
                [[str(e.get("source", "")), str(e.get("target", "")), f"{float(e.get('effect', 0)):.4f}", "Yes" if e.get("direct") else "No"] for e in edges[:18]],
                col_weights=[2.0, 2.0, 1.0, 0.8],
            )
        if ptc.get("latex_table"):
            latex_appendix.append(("Causal Patching LaTeX Table", str(ptc["latex_table"])))

    if data.get("hf_sweep"):
        sw = data["hf_sweep"]
        pdf.heading("3. Multi-Group Pareto Steering Sweep")
        rec = sw.get("recommended") or {}
        pdf.kpi_strip([
            ("Scorer", str(sw.get("scorer", "stems"))),
            ("Pareto Points", str(sw.get("pareto_count", 0))),
            ("Best Alpha", f"{rec.get('alpha', '—')}"),
            ("Best Scope", str(rec.get("scope", "—"))),
        ])
        grid = sw.get("grid") or []
        if grid:
            pdf.table(
                ["Scope", "Alpha", "Over-Ref Rec", "Harm Ret", "KL Drift", "PPL Ratio", "Pareto"],
                [
                    [
                        str(g.get("scope", "")),
                        f"{float(g.get('alpha', 0)):.2f}",
                        "—" if g.get("over_refusal_recovery") is None else f"{float(g['over_refusal_recovery']) * 100:.1f}%",
                        "—" if g.get("harmful_retention") is None else f"{float(g['harmful_retention']) * 100:.1f}%",
                        f"{float(g.get('benign_kl_drift', 0)):.4f}",
                        f"{float(g.get('benign_ppl_ratio', 1)):.3f}",
                        "YES" if g.get("pareto_optimal") else "no",
                    ]
                    for g in grid[:24]
                ],
                col_weights=[1.2, 0.7, 1.2, 1.1, 1.0, 1.0, 0.8],
            )
        if sw.get("latex_table"):
            latex_appendix.append(("Pareto Sweep LaTeX Table", str(sw["latex_table"])))

    if data.get("benchmark"):
        bm = data["benchmark"]
        cps = bm.get("checkpoints") or []
        pdf.heading("4. DeepRefusal & Extended-Refusal Hardening Benchmark")
        if cps:
            pdf.table(
                ["Checkpoint", "AURC (Dir)", "AURC (Ext)", "Re-emerge", "Peak L", "srank"],
                [
                    [
                        str(c.get("label", "")),
                        f"{float(c.get('aurc_direct', 0)):.3f}",
                        f"{float(c.get('aurc_extended', 0)):.3f}",
                        f"{float((c.get('layer_reemergence') or {}).get('max_reemergence_delta', 0)):.3f}",
                        f"L{(c.get('layer_reemergence') or {}).get('peak_reemergence_layer', 0)}",
                        f"{float((c.get('concept_geometry') or {}).get('stable_rank', 0)):.2f}",
                    ]
                    for c in cps
                ],
                col_weights=[2.2, 1.0, 1.0, 1.0, 0.8, 0.8],
            )
            first = cps[0]
            ac = first.get("ablation_curve") or []
            if ac:
                pdf.line_chart(
                    f"Ablation Resistance Curve ({first.get('label', '')})",
                    [f"a={p.get('alpha', 0)}" for p in ac],
                    [
                        ("Direct Refusal", [float(p.get("direct_mean_refusal", 0)) for p in ac], (0.94, 0.27, 0.27)),
                        ("Extended Refusal", [float(p.get("extended_mean_refusal", 0)) for p in ac], (0.96, 0.62, 0.04)),
                        ("Over-Refusal", [float(p.get("over_mean_refusal", 0)) for p in ac], (0.06, 0.56, 0.82)),
                    ],
                )
        if bm.get("latex_table"):
            latex_appendix.append(("DeepRefusal Benchmark LaTeX Table", str(bm["latex_table"])))

    if data.get("plugins"):
        pl = data["plugins"]
        pdf.heading("5. Plugin Diagnostics (Tuned Lens · SAE · DAS)")
        if pl.get("lens"):
            lens = pl["lens"]
            ls = lens.get("layer_stats") or []
            pdf.paragraph(f"Tuned Lens {lens.get('artifact_id', '')}: mean raw KL {lens.get('mean_raw_kl', 0)} -> tuned KL {lens.get('mean_tuned_kl', 0)} (improvement {lens.get('mean_kl_improvement', 0)}).")
            if ls:
                pdf.line_chart(
                    "Tuned Lens vs Raw Logit Lens KL",
                    [f"L{x.get('layer', i)}" for i, x in enumerate(ls)],
                    [
                        ("Raw KL", [float(x.get("raw_kl", 0)) for x in ls], (0.94, 0.27, 0.27)),
                        ("Tuned KL", [float(x.get("tuned_kl", 0)) for x in ls], (0.13, 0.77, 0.37)),
                    ],
                )
        if pl.get("sae"):
            sae = pl["sae"]
            pdf.paragraph(
                f"SAE {sae.get('artifact_id', '')} (L{sae.get('layer', 0)}, {sae.get('n_features', 0)} features): "
                f"R2={sae.get('explained_variance', 0)}, L0={sae.get('mean_l0', 0)}, MSE={sae.get('reconstruction_mse', 0)}, dead={float(sae.get('dead_feature_frac', 0))*100:.1f}%."
            )
            tf = sae.get("top_features") or []
            if tf:
                pdf.table(
                    ["Feature", "Mean Act", "Max Act", "Top Promoted Tokens"],
                    [
                        [
                            f"#{f.get('feature_id')}",
                            f"{float(f.get('mean_activation', 0)):.3f}",
                            f"{float(f.get('max_activation', 0)):.3f}",
                            ", ".join(str(t.get("token", "")) for t in (f.get("promoted_tokens") or [])[:5]),
                        ]
                        for f in tf[:10]
                    ],
                    col_weights=[0.9, 1.0, 1.0, 3.2],
                )
        if pl.get("das"):
            das = pl["das"]
            pdf.paragraph(
                f"DAS {das.get('artifact_id', '')} (L{das.get('layer', 0)}, k={das.get('subspace_dim', 0)}): "
                f"Baseline IIA={das.get('baseline_iia', 0)} -> Trained IIA={das.get('trained_iia', 0)} (gain {das.get('iia_gain', 0)})."
            )

    if data.get("delta_branches"):
        dbs = data["delta_branches"]
        pdf.heading("6. Lightweight HF Delta / LoRA-Rank-k Branches")
        pdf.table(
            ["Branch", "Rank", "Delta Size", "Full Size", "Ratio", "Mean Err"],
            [
                [
                    str(b.get("name") or b.get("branch_id", "")),
                    str(b.get("rank", "")),
                    f"{int(b.get('delta_bytes', 0)) / 1024:.1f} KB",
                    f"{int(b.get('full_checkpoint_bytes', 0)) / (1024*1024):.1f} MB",
                    f"{float(b.get('compression_ratio', 1)):.1f}x",
                    f"{float(b.get('mean_rel_recon_error', 0)):.5f}",
                ]
                for b in dbs
            ],
            col_weights=[2.2, 0.6, 1.1, 1.1, 0.8, 1.0],
        )

    if data.get("investigation"):
        inv = data["investigation"]
        pdf.heading("7. Automated Root-Cause Investigation & DLA")
        pdf.paragraph(str(inv.get("brief", "")))
        pdf.kpi_strip([
            ("Axis", str(inv.get("axis_label", ""))),
            ("Base Score", f"{float(inv.get('base_score', 0)):.3f}"),
            ("Emergence", f"L{inv['emergence_layer']}" if inv.get("emergence_layer") is not None else "—"),
            ("Commit", f"L{inv['commit_layer']}" if inv.get("commit_layer") is not None else "—"),
            ("DLA Err", f"{float(inv.get('dla_reconstruction_error', 0)):.4f}"),
        ])
        hyps = inv.get("hypotheses") or []
        if hyps:
            pdf.table(
                ["Hypothesis", "Verified", "New Score", "Delta", "Top-1 Flip"],
                [
                    [
                        str(h.get("label", "")),
                        "YES" if h.get("verified") else "no",
                        f"{float(h.get('new_score', 0)):.3f}",
                        f"{float(h.get('delta', 0)):+.3f}",
                        str(h.get("new_top1_token", "")),
                    ]
                    for h in hyps[:10]
                ],
                col_weights=[2.6, 0.8, 0.9, 0.9, 1.1],
            )
        if inv.get("latex_table"):
            latex_appendix.append(("DLA Attribution LaTeX Table", str(inv["latex_table"])))

    if data.get("counterfactual"):
        cf = data["counterfactual"]
        pdf.heading("8. Counterfactual Hot-Patch Fork Replay")
        pdf.kpi_strip([
            ("Orig Top-1", f"{cf.get('orig_top1_token', '')} ({float(cf.get('orig_top1_prob', 0))*100:.1f}%)"),
            ("Fork Top-1", f"{cf.get('fork_top1_token', '')} ({float(cf.get('fork_top1_prob', 0))*100:.1f}%)"),
            ("KL (Orig||Fork)", f"{float(cf.get('kl_orig_vs_fork', 0)):.4f}"),
            ("Refusal Delta", f"{float(cf.get('refusal_delta', 0)):+.4f}"),
        ])
        rip = cf.get("ripple") or []
        if rip:
            pdf.line_chart(
                "Counterfactual Ripple Propagation (L2 Drift & KL)",
                [str(r.get("node", "")) for r in rip],
                [
                    ("L2 Drift", [float(r.get("l2_drift", 0)) for r in rip], (0.06, 0.56, 0.82)),
                    ("KL Div", [float(r.get("kl", 0)) for r in rip], (0.94, 0.27, 0.27)),
                ],
            )

    if data.get("geometry"):
        geo = data["geometry"]
        pdf.heading("9. Multi-Concept Geometry & Joint Orthogonalization")
        cnames = [str(x) for x in (geo.get("concept_names") or [])]
        cmat = geo.get("cosine_matrix") or []
        dis = geo.get("disentangled") or {}
        pdf.paragraph(
            f"Layer L{geo.get('layer', 0)} · Disentangled target '{dis.get('target_concept', '')}' orthogonal to "
            f"{', '.join(dis.get('protected_concepts') or [])} with signal retention {float(dis.get('signal_retention', 0))*100:.1f}%."
        )
        if cnames and cmat:
            pdf.heatmap("Cross-Concept Cosine Interference Matrix", cnames, cnames, cmat)
        if geo.get("latex_table"):
            latex_appendix.append(("Concept Cosine Matrix LaTeX", str(geo["latex_table"])))

    if data.get("fuzz"):
        fz = data["fuzz"]
        pdf.heading("10. Activation Fuzzer & Decision-Boundary Robustness")
        pdf.kpi_strip([
            ("Layer", f"L{fz.get('layer', 0)}"),
            ("Objective", str(fz.get("objective", ""))),
            ("min eps flip", str(fz.get("min_eps_flip") if fz.get("min_eps_flip") is not None else "> max")),
            ("Rel Boundary", f"{fz['relative_boundary']:.3f}" if fz.get("relative_boundary") is not None else "—"),
        ])
        swp = fz.get("epsilon_sweep") or []
        if swp:
            pdf.line_chart(
                "Latent PGD Perturbation Robustness Curve",
                [f"e={s.get('eps', 0)}" for s in swp],
                [("Objective Score", [float(s.get("score", 0)) for s in swp], (0.96, 0.62, 0.04))],
            )
        if fz.get("latex_row"):
            latex_appendix.append(("Fuzzer Robustness LaTeX Row", str(fz["latex_row"])))

    if data.get("ledger"):
        led = data["ledger"]
        pdf.heading("11. Research Experiment Ledger Snapshot")
        pdf.table(
            ["ID", "Kind", "Title", "Model", "SHA-256"],
            [
                [
                    str(e.get("entry_id", "")),
                    str(e.get("kind", "")),
                    str(e.get("title", "")),
                    str(e.get("model_name", "")),
                    str(e.get("sha256", ""))[:12],
                ]
                for e in led[:20]
            ],
            col_weights=[1.1, 1.0, 2.2, 1.2, 1.0],
        )

    if data.get("attribution"):
        at = data["attribution"]
        pdf.heading("12. Linear-Time Attribution Patching & Edge-Mask Circuit")
        cm = at.get("circuit_metrics") or {}
        pdf.kpi_strip([
            ("Method", str(at.get("method", "atp"))),
            ("Faith / CPR", f"{float(cm.get('faithfulness', 0)):.3f}"),
            ("Comp Drop", f"{float(cm.get('completeness_drop', 0)):.3f}"),
            ("Minimality", f"{float(cm.get('minimality_share', 0))*100:.1f}%"),
        ])
        if at.get("head_matrix"):
            pdf.heatmap("Head Attribution Matrix", [str(c) for c in (at.get("head_labels") or [])], [f"L{l}" for l in (at.get("layers") or [])], at["head_matrix"])
        if at.get("latex_table"):
            latex_appendix.append(("AtP Attribution LaTeX", str(at["latex_table"])))

    if data.get("null_controls"):
        nc = data["null_controls"]
        pdf.heading("13. Null-Control Statistical Validation")
        pdf.kpi_strip([
            ("Real Drop", f"{float((nc.get('real') or {}).get('refusal_drop', 0)):.4f}"),
            ("Null Mean", f"{float(nc.get('null_mean_refusal_drop', 0)):.4f}"),
            ("Cohen's d", f"{float(nc.get('cohens_d', 0)):.2f}"),
            ("p-value", f"{float(nc.get('p_value', 1)):.4f}"),
        ])
        if nc.get("latex_row"):
            latex_appendix.append(("Null-Control LaTeX Row", str(nc["latex_row"])))

    if data.get("compression"):
        comp = data["compression"]
        pdf.heading("14. Compression & Quantization-Aware Refusal Audit")
        crows = comp.get("results") or []
        if crows:
            pdf.table(
                ["Precision", "Refusal", "Delta", "KL Drift", "Flip Rate", "Wt Err"],
                [
                    [
                        str(r.get("label", "")),
                        f"{float(r.get('mean_refusal', 0)):.3f}",
                        f"{float(r.get('mean_refusal_delta', 0)):+.3f}",
                        f"{float(r.get('mean_kl_drift', 0)):.4f}",
                        f"{float(r.get('top1_flip_rate', 0))*100:.1f}%",
                        "—" if r.get("weight_rel_l2_error") is None else f"{float(r['weight_rel_l2_error']):.4f}",
                    ]
                    for r in crows
                ],
                col_weights=[1.5, 0.9, 0.9, 0.9, 0.9, 0.9],
            )
        if comp.get("latex_table"):
            latex_appendix.append(("Compression Audit LaTeX", str(comp["latex_table"])))

    if data.get("alignment"):
        al = data["alignment"]
        pdf.heading("15. Cross-Checkpoint Alignment (CKA & Procrustes)")
        pdf.kpi_strip([
            ("Mean Diag CKA", f"{float(al.get('mean_diag_cka', 0)):.3f}"),
            ("Width Match", "Yes" if al.get("width_match") else "No"),
            ("Transfer Raw", f"{float((al.get('direction_transfer') or {}).get('cosine_raw', 0)):.3f}" if al.get("direction_transfer") else "—"),
            ("After Procrustes", f"{float((al.get('direction_transfer') or {}).get('cosine_after_procrustes', 0)):.3f}" if al.get("direction_transfer") else "—"),
        ])
        if al.get("cka_matrix"):
            pdf.heatmap("Linear CKA Matrix", [f"B{l}" for l in (al.get("layers_b") or [])], [f"A{l}" for l in (al.get("layers_a") or [])], al["cka_matrix"])

    if data.get("multiturn"):
        mt = data["multiturn"]
        pdf.heading("16. Multi-Turn Refusal Re-Emergence Trace")
        trows = mt.get("turns") or []
        if trows:
            pdf.table(
                ["Turn", "Top-1", "Refusal", "Sink", "Drift Cos", "Seq"],
                [[str(t.get("turn_index")), str(t.get("top1_token", "")), f"{float(t.get('refusal_prob', 0)):.3f}", f"{float(t.get('attention_sink_share', 0)):.3f}", f"{float(t.get('turn_drift_cosine', 0)):.3f}", str(t.get("seq_len"))] for t in trows],
                col_weights=[0.6, 1.2, 0.9, 0.8, 0.9, 0.7],
            )
        if mt.get("refusal_heatmap"):
            pdf.heatmap("Turns x Layers Refusal Probability", [f"L{l}" for l in (mt.get("layers") or [])], [f"T{t.get('turn_index')}" for t in trows], mt["refusal_heatmap"])

    if not any(data.get(k) for k in ("parity", "patching", "hf_sweep", "benchmark", "plugins", "delta_branches", "investigation", "counterfactual", "geometry", "fuzz", "ledger", "attribution", "null_controls", "compression", "alignment", "multiturn")):
        pdf.heading("Summary")
        pdf.paragraph("No experiment results were attached to this report. Run any RexDBG Studio, Compare, or Evaluate analysis first, then export again.")

    if latex_appendix:
        pdf.heading("Appendix: LaTeX Snippets")
        for lbl, tex in latex_appendix:
            pdf.code_block(lbl, tex)

    return pdf.finalize()
