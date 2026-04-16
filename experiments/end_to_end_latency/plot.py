import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "patch_results.csv"

# ---- load ----
df = pd.read_csv(CSV_PATH)

# ---- normalize model names if needed ----
# If your CSV already uses YOLOv8x/YOLOv8m/YOLOv8n, this does nothing harmful.
def normalize_model(m: str) -> str:
    m = str(m).strip()
    m = m.replace("YOLOv8 Extra Large:", "YOLOv8x")
    m = m.replace("YOLOv8 Medium:", "YOLOv8m")
    m = m.replace("YOLOv8 Nano:", "YOLOv8n")
    return m

df["model"] = df["model"].apply(normalize_model)

# Keep only expected models (optional but helps avoid surprises)
model_order = ["YOLOv8x", "YOLOv8m", "YOLOv8n"]
df = df[df["model"].isin(model_order)].copy()

# ---- choose how to collapse repeated runs per model ----
# Option A: mean across runs
agg = df.groupby("model", as_index=True).mean(numeric_only=True)

# Option B (comment A, uncomment B): last run per model (by file order)
# agg = df.groupby("model", as_index=False).tail(1).set_index("model")

# Ensure correct order
agg = agg.loc[model_order]

# ---- data for plotting ----
categories = ["Full Frame", "Patch 1", "Patch 2", "Patch 3", "Patch 4"]
col_map = {
    "Full Frame": "full_frame_ms",
    "Patch 1": "cum_patch1_ms",
    "Patch 2": "cum_patch2_ms",
    "Patch 3": "cum_patch3_ms",
    "Patch 4": "cum_patch4_ms",
}

# values shape: (num_models, num_categories) = (3, 5)
vals = np.vstack([agg[col_map[c]].to_numpy() for c in categories]).T

labels = model_order
x = np.arange(len(categories))  # 5 groups on x-axis (Full, P1..P4)
width = 0.22                    # 3 bars per group

fig, ax = plt.subplots(figsize=(11, 6))

# Bars within each category ordered: x, m, n
for i, model in enumerate(labels):
    ax.bar(x + (i - 1) * width, vals[i], width, label=model)

ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.set_ylabel("Response Time (ms)")
ax.set_xlabel("CV Inference Run")
ax.set_title("Response Time (NUM_PATCHES = 4): Full Frame vs Patch Completion (Cumulative)")

ax.legend()
plt.tight_layout()
plt.savefig('patch_response_times_4patches.png', dpi=150, bbox_inches='tight')
