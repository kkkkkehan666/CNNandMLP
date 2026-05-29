import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Load synthetic data
# -------------------------
X_syn = np.load("/Users/kehanjiao/PycharmProjects/PythonProject/TLforTS/data/synthetic/ts_synth_X.npy")
y_syn = np.load("/Users/kehanjiao/PycharmProjects/PythonProject/TLforTS/data/synthetic/ts_synth_y.npy")

# -------------------------
# Load experimental data
# -------------------------
X_exp = np.load("/Users/kehanjiao/PycharmProjects/PythonProject/TLforTS/data/experimental/TS_spectra.npy")
Te_exp = np.load("/Users/kehanjiao/PycharmProjects/PythonProject/TLforTS/data/experimental/Te.npy")
ne_exp = np.load("/Users/kehanjiao/PycharmProjects/PythonProject/TLforTS/data/experimental/ne.npy")

# -------------------------
# Extract synthetic labels
# -------------------------
ne_syn = y_syn[:, 0]
Te_syn = y_syn[:, 1]

# -------------------------
# Basic dataset info
# -------------------------
print("Synthetic spectra shape:", X_syn.shape)
print("Synthetic label shape:", y_syn.shape)
print("Experimental spectra shape:", X_exp.shape)
print("Experimental Te shape:", Te_exp.shape)
print("Experimental ne shape:", ne_exp.shape)

print("\nSynthetic dataset statistics")
print("ne range:", ne_syn.min(), "to", ne_syn.max())
print("Te range:", Te_syn.min(), "to", Te_syn.max())

print("\nExperimental dataset statistics")
print("ne range:", ne_exp.min(), "to", ne_exp.max())
print("Te range:", Te_exp.min(), "to", Te_exp.max())


# ====================================================
# Helper functions
# ====================================================

def normalize_rows(arr):
    row_min = arr.min(axis=1, keepdims=True)
    row_max = arr.max(axis=1, keepdims=True)
    denom = row_max - row_min
    denom[denom == 0] = 1.0
    return (arr - row_min) / denom


def plot_mean_region(ax, x, arr, label):
    mean = arr.mean(axis=0)
    ax.plot(x, mean, linewidth=2, label=label)


def plot_mean_std_region(ax, x, arr, label):
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    ax.plot(x, mean, linewidth=2, label=label)
    ax.fill_between(x, mean - std, mean + std, alpha=0.2)


# ====================================================
# Normalize spectra
# ====================================================

X_syn_norm = normalize_rows(X_syn)
X_exp_norm = normalize_rows(X_exp)

n_channels = X_syn.shape[1]
channels = np.arange(n_channels)

# ====================================================
# Define collective / non-collective channel regions
# ====================================================
# Adjust these boundaries if you know the exact physical region.
# Example choice:
#   left non-collective:   0   ~ 155
#   collective center:     156 ~ 355
#   right non-collective:  356 ~ 511

collect_start = 156
collect_end = 356   # python slicing excludes this endpoint

# collective region
syn_collect = X_syn_norm[:, collect_start:collect_end]
exp_collect = X_exp_norm[:, collect_start:collect_end]
x_collect = np.arange(collect_start, collect_end)

# non-collective region = left + right concatenated
syn_noncollect = np.concatenate(
    [X_syn_norm[:, :collect_start], X_syn_norm[:, collect_end:]],
    axis=1
)
exp_noncollect = np.concatenate(
    [X_exp_norm[:, :collect_start], X_exp_norm[:, collect_end:]],
    axis=1
)

# x-axis for combined non-collective region
x_noncollect = np.arange(syn_noncollect.shape[1])

print("\nCollective region shape (synthetic):", syn_collect.shape)
print("Collective region shape (experimental):", exp_collect.shape)
print("Non-collective region shape (synthetic):", syn_noncollect.shape)
print("Non-collective region shape (experimental):", exp_noncollect.shape)


# ====================================================
# Plot 1: Normalized mean spectrum comparison (collective)
# ====================================================

fig, ax = plt.subplots(figsize=(10, 6))
plot_mean_region(ax, x_collect, syn_collect, "Synthetic")
plot_mean_region(ax, x_collect, exp_collect, "Experimental")

ax.set_xlabel("Spectral channel")
ax.set_ylabel("Normalized intensity")
ax.set_title("Collective Region: Normalized Mean Spectrum")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()


# ====================================================
# Plot 2: Normalized mean spectrum comparison (non-collective)
# ====================================================

fig, ax = plt.subplots(figsize=(10, 6))
plot_mean_region(ax, x_noncollect, syn_noncollect, "Synthetic")
plot_mean_region(ax, x_noncollect, exp_noncollect, "Experimental")

ax.set_xlabel("Combined non-collective channel index")
ax.set_ylabel("Normalized intensity")
ax.set_title("Non-collective Region: Normalized Mean Spectrum")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()


# ====================================================
# Plot 3: Normalized mean ± std comparison (collective)
# ====================================================

fig, ax = plt.subplots(figsize=(10, 6))
plot_mean_std_region(ax, x_collect, syn_collect, "Synthetic")
plot_mean_std_region(ax, x_collect, exp_collect, "Experimental")

ax.set_xlabel("Spectral channel")
ax.set_ylabel("Normalized intensity")
ax.set_title("Collective Region: Normalized Mean ± Std")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()


# ====================================================
# Plot 4: Normalized mean ± std comparison (non-collective)
# ====================================================

fig, ax = plt.subplots(figsize=(10, 6))
plot_mean_std_region(ax, x_noncollect, syn_noncollect, "Synthetic")
plot_mean_std_region(ax, x_noncollect, exp_noncollect, "Experimental")

ax.set_xlabel("Combined non-collective channel index")
ax.set_ylabel("Normalized intensity")
ax.set_title("Non-collective Region: Normalized Mean ± Std")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()