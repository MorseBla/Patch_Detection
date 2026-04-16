import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "patch_results.csv"
OUT_PNG = "patch_response_times_16patches.png"

df = pd.read_csv(CSV_PATH)

def normalize_model(m: str) -> str:
    m = str(m).strip()
    m = m.replace("YOLOv8 Extra Large:", "YOLOv8x")
    m = m.replace("YOLOv8 Medium:", "YOLOv8m")
    m = m.replace("YOLOv8 Nano:", "YOLOv8n")
    return m

df["model"] = df["model"].apply(normalize_model)

model_order = ["YOLOv8x", "YOLOv8m", "YOLOv8n"]
df = df[df["model"].isin(model_order)].copy()

# last run per model (since CSV appends over time)
last = df.groupby("model", as_index=False).tail(1).set_index("model")
last = last.loc[model_order]

categories = ["Full Frame", "Finish 1", "Finish 2", "Finish 3", "Finish 4", "Finish 16 (Total)"]
col_map = {
    "Full Frame": "full_frame_ms",
    "Finish 1": "cum_patch1_ms",
    "Finish 2": "cum_patch2_ms",
    "Finish 3": "cum_patch3_ms",
    "Finish 4": "cum_patch4_ms",
    "Finish 16 (Total)": "total_patch_ms",
}

vals = np.vstack([last[col_map[c]].to_numpy() for c in categories]).T  # (3, 6)

x = np.arange(len(categories))
width = 0.24

fig, ax = plt.subplots(figsize=(12, 6))

for i, model in enumerate(model_order):
    ax.bar(x + (i - 1) * width, vals[i], width, label=model)

ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.set_ylabel("Response Time (ms)")
ax.set_xlabel("CV Inference Run")
ax.set_title("Response Time (NUM_PATCHES = 16): Full Frame vs Patch Completion (Cumulative)")
ax.legend()

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")

print(f"Saved: {OUT_PNG}")
