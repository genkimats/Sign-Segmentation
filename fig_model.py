import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.size": 7.0, "mathtext.fontset": "cm"})
INK = "#222222"; EDGE = "#444444"
FILL = {"in": "#ffffff", "enc": "#e8eef7", "mlp": "#d6e2f3", "fuse": "#f3e6d0", "seq": "#e4efe0", "out": "#f2f2f2"}

def box(ax, x, y, w, h, text, kind, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=EDGE, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)
    return (x, y, w, h)

def arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=EDGE,
                                                     shrinkA=0, shrinkB=0, mutation_scale=8))

def right(b):  return (b[0] + b[2], b[1] + b[3] / 2)
def left(b):   return (b[0], b[1] + b[3] / 2)

fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), gridspec_kw={"height_ratios": [1.25, 1.0]})
for ax in axes:
    ax.set_xlim(-0.1, 14.35); ax.axis("off")

# (a) feature-specific encoders
ax = axes[0]; ax.set_ylim(0, 4.3)
ax.text(0.0, 4.15, "(a) Feature-specific encoders (proposed)", fontweight="bold", va="top")
rows = [(3.0, "Body and hand\nkeypoints (65 $\\times$ 3)", "ST-GCN\n2 blocks\n(body-hand graph)"),
        (1.75, "Hand shape\n(HaMeR rotations,\n288 values)", None),
        (0.5, "Face keypoints\n(31 $\\times$ 2)", "ST-GCN\n2 blocks\n(face graph)")]
branches = []
for y, lab, enc in rows:
    b_in = box(ax, 0.0, y, 2.2, 0.9, lab, "in")
    if enc:
        b_enc = box(ax, 2.6, y, 2.1, 0.9, enc, "enc"); arrow(ax, right(b_in), left(b_enc)); src = b_enc
    else:
        src = b_in
    b_mlp = box(ax, 5.1, y, 1.7, 0.9, "Branch MLP\n(256)", "mlp"); arrow(ax, right(src), left(b_mlp))
    branches.append(b_mlp)
b_cat = box(ax, 7.2, 0.5, 1.65, 3.4, "Concatenate\n(3 $\\times$ 256)\n\n$\\downarrow$\n\nFusion MLP\n(256)", "fuse")
for b in branches:
    arrow(ax, right(b), (b_cat[0], b[1] + b[3] / 2))
b_lstm = box(ax, 9.25, 1.65, 1.6, 1.1, "BiLSTM\n4 layers\n256 units\nper direction", "seq"); arrow(ax, right(b_cat), left(b_lstm))
b_head = box(ax, 11.2, 1.65, 1.35, 1.1, "Linear +\nsoftmax:\nP(O), P(I),\nP(B)", "out"); arrow(ax, right(b_lstm), left(b_head))
b_dec = box(ax, 12.9, 1.65, 1.3, 1.1, "Decoder\n$\\downarrow$\nphrases", "out"); arrow(ax, right(b_head), left(b_dec))

# (b) early fusion
ax = axes[1]; ax.set_ylim(0, 3.4)
ax.text(0.0, 3.3, "(b) Early fusion (same inputs)", fontweight="bold", va="top")
b_kp = box(ax, 0.0, 1.75, 2.2, 0.95, "Body, hand and\nface keypoints\n(96 points)", "in")
b_ha = box(ax, 0.0, 0.35, 2.2, 0.95, "Hand shape\n(HaMeR rotations,\n288 values)", "in")
b_tc = box(ax, 2.6, 1.75, 2.1, 0.95, "Per-joint temporal\nconvolution\n2 blocks", "enc")
arrow(ax, right(b_kp), left(b_tc))
b_cat2 = box(ax, 5.1, 0.35, 1.7, 2.35, "Flatten and\nconcatenate\n(6,432)", "fuse")
arrow(ax, right(b_tc), (b_cat2[0], 2.225)); arrow(ax, right(b_ha), (b_cat2[0], 0.825))
b_lin = box(ax, 7.3, 1.0, 1.55, 1.05, "One linear\nprojection\n(256)", "fuse"); arrow(ax, right(b_cat2), left(b_lin))
b_lstm2 = box(ax, 9.25, 1.0, 1.6, 1.05, "BiLSTM\n4 layers\n128 units\nper direction", "seq"); arrow(ax, right(b_lin), left(b_lstm2))
b_head2 = box(ax, 11.2, 1.0, 1.35, 1.05, "Linear +\nsoftmax:\nP(O), P(I),\nP(B)", "out"); arrow(ax, right(b_lstm2), left(b_head2))
b_dec2 = box(ax, 12.9, 1.0, 1.3, 1.05, "Decoder\n$\\downarrow$\nphrases", "out"); arrow(ax, right(b_head2), left(b_dec2))

fig.tight_layout(h_pad=0.6)
fig.savefig("/home/claude/thesis/fig_model.pdf", bbox_inches="tight")
fig.savefig("/home/claude/thesis/figsrc/fig_model_preview.png", dpi=170, bbox_inches="tight")