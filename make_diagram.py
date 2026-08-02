"""Generates graph_diagram.png -- the required architecture diagram."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as MplPath

fig, ax = plt.subplots(figsize=(12, 7.5))
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
ax.axis("off")

BOX = dict(boxstyle="round,pad=0.4", linewidth=1.6)

def box(x, y, w, h, text, fc, ec="#222222"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, **BOX, facecolor=fc, edgecolor=ec, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5,
             fontweight="bold", zorder=3, color="#1a1a1a")

def arrow(x1, y1, x2, y2, label="", color="#333333", style="-|>", rad=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                         color=color, linewidth=1.6, zorder=1,
                         connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.18, label, ha="center", fontsize=8.5, color=color, style="italic")

# Title
ax.text(6, 7.6, "OrbitDesk Support Agent Network — LangGraph Architecture",
        ha="center", fontsize=13.5, fontweight="bold")

# START
box(0.3, 6.2, 1.3, 0.7, "START", "#e8e8e8")

# Triage
box(2.1, 6.2, 2.3, 0.9, "TRIAGE\n(safety net +\nscore-based routing)", "#cfe8ff")

# Retrieval
box(2.1, 4.4, 2.3, 0.9, "RETRIEVAL\n(HF embedding\nmodel, top-k)", "#d7f5d7")

# Generation
box(2.1, 2.6, 2.3, 0.9, "GENERATION\n(local HF LLM,\ncontext-only)", "#ffe9c2")

# Verification
box(6.0, 2.6, 2.6, 0.9, "VERIFICATION\n(grounding + sources\n+ schema check)", "#ffd6d6")

# Out-of-scope fixed response (branch)
box(6.0, 5.6, 2.6, 0.9, "Fixed safe response\n(no model call)\nsource: KB-010", "#e5d6ff")

# END
box(9.6, 4.0, 1.3, 0.9, "END\n(structured\nJSON output)", "#e8e8e8")

# Safe failure note
box(6.0, 0.9, 2.6, 0.9, "safe_failure\n(after 1 failed retry)\nrequires_human=True", "#ffb3b3")

# Arrows: main path
arrow(1.6, 6.55, 2.1, 6.65, "")
arrow(3.25, 6.2, 3.25, 5.3, "not out_of_scope")
arrow(3.25, 4.4, 3.25, 3.5, "")
arrow(4.4, 3.05, 6.0, 3.05, "")

# Triage -> fixed response (out_of_scope branch)
arrow(4.15, 6.75, 6.0, 6.05, "out_of_scope", rad=-0.15)
arrow(7.3, 5.6, 7.3, 3.5, "")

# Verification -> END (pass)
arrow(8.6, 3.35, 9.6, 4.2, "pass")

# Verification -> Generation (retry, once)
arrow(6.6, 3.5, 4.4, 3.2, "fail, retries left\n(revision_count += 1)", color="#b30000", rad=0.35)

# Verification -> safe_failure (retries exhausted)
arrow(7.1, 2.6, 7.1, 1.8, "fail, no retries left", color="#b30000")
arrow(7.5, 1.35, 9.6, 4.0, "requires_human=True", color="#b30000", rad=-0.25)

# Legend / notes
ax.text(0.2, 0.5,
        "State shared across all nodes (GraphState): question, classification, retrieved_ids,\n"
        "answer, sources, confidence, requires_human, reason, warnings, revision_count, node_log.\n"
        "Loop protection: verification caps retries at 1 -> guaranteed termination (max 6 node calls).",
        fontsize=8.7, color="#333333")

plt.tight_layout()
plt.savefig("graph_diagram.png", dpi=170, bbox_inches="tight")
print("saved graph_diagram.png")
