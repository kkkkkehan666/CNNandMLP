"""
Synthetic Thomson-scattering dataset generator
- Non-collective (lambda_scatt_param < 1): Gaussian models with Raman calibration + notch + noise
- Collective (1 <= lambda_scatt_param < 3): PlasmaPy spectral_density + remove IAW region + noise

Outputs:
  X: (N, 512) spectra
  y: (N, 2) labels [ne_cm^-3, Te_eV]
  meta: dict with regime flags and scattering parameters
"""

from __future__ import annotations

import math
import numpy as np

# ---- Optional: PlasmaPy for collective spectra ----
try:
    from plasmapy.diagnostics import thomson
    import astropy.units as u
    PLASMAPY_AVAILABLE = True
except Exception:
    PLASMAPY_AVAILABLE = False


# ----------------------------
# Physics helpers
# ----------------------------

# Constants (SI)
EPS0 = 8.8541878128e-12
E_CHARGE = 1.602176634e-19
K_B = 1.380649e-23

EV_TO_K = 11604.518121550082  # 1 eV in Kelvin (k_B*T = eV*e, but Debye uses k_B*T in Joules; see below)


def debye_length_m(ne_cm3: float, Te_eV: float) -> float:
    """
    Debye length: lambda_D = sqrt(eps0 * kB*T / (ne * e^2))
    Use T in Joules: T_J = Te_eV * e
    ne in m^-3
    """
    ne_m3 = ne_cm3 * 1e6
    T_J = Te_eV * E_CHARGE
    return math.sqrt(EPS0 * T_J / (ne_m3 * E_CHARGE**2))


def scattering_k_mag_1_per_m(lambda0_nm: float = 532.0, theta_deg: float = 90.0) -> float:
    """
    |k| = 4*pi / lambda0 * sin(theta/2)
    lambda0 in meters
    """
    lambda0_m = lambda0_nm * 1e-9
    theta = math.radians(theta_deg)
    return (4.0 * math.pi / lambda0_m) * math.sin(theta / 2.0)


def scattering_parameter_lambda(ne_cm3: float, Te_eV: float, lambda0_nm: float = 532.0, theta_deg: float = 90.0) -> float:
    """
    Paper uses a "scattering parameter" (often alpha) = 1 / (|k| * lambda_D).
    (They denote it with a Greek letter; we'll call it lam_param.)
    """
    k = scattering_k_mag_1_per_m(lambda0_nm, theta_deg)
    lamD = debye_length_m(ne_cm3, Te_eV)
    return 1.0 / (k * lamD)


# ----------------------------
# Spectrum models
# ----------------------------

def make_wavelength_axis_nm(n_bins: int = 512, nm_per_bin: float = 0.0388, center_nm: float = 532.0) -> np.ndarray:
    """
    Build wavelength axis similar to the paper (512 bins, 0.0388 nm/bin).
    Centered at 532 nm.
    """
    half = (n_bins - 1) / 2.0
    idx = np.arange(n_bins, dtype=np.float64)
    return center_nm + (idx - half) * nm_per_bin


def gaussian_notch(wavelength_nm: np.ndarray, center_nm: float = 532.0, denom: float = 0.4608) -> np.ndarray:
    """
    Notch function used in the paper:
      G = 1 - exp(-(lambda - lambda0)^2 / denom)
    """
    x2 = (wavelength_nm - center_nm) ** 2
    return 1.0 - np.exp(-x2 / denom)


def noncollective_gaussian_spectrum(
    wavelength_nm: np.ndarray,
    ne_cm3: float,
    Te_eV: float,
    s_cm3_per_count: float = 3.11e10,   # Raman calibration factor from the paper
    center_nm: float = 532.0,
    noise_std_counts: float = 102.5,
    apply_notch: bool = True,
) -> np.ndarray:
    """
    Implements the paper's Eq. (9) for the non-collective regime:
      f(lambda) = (ne/s) * sqrt(0.903/(2*pi*Te)) * exp(-0.903*(lambda-l0)^2 / (2*Te))

    Returns intensity in counts/bin/shot-like units.
    """
    if Te_eV <= 0:
        raise ValueError("Te_eV must be > 0")

    pref = (ne_cm3 / s_cm3_per_count) * math.sqrt(0.903 / (2.0 * math.pi * Te_eV))
    expo = np.exp(-0.903 * (wavelength_nm - center_nm) ** 2 / (2.0 * Te_eV))
    spec = pref * expo

    if apply_notch:
        spec = spec * gaussian_notch(wavelength_nm, center_nm=center_nm)

    if noise_std_counts > 0:
        spec = spec + np.random.normal(loc=0.0, scale=noise_std_counts, size=spec.shape)

    return spec.astype(np.float32)


def collective_plasmapy_spectrum(
    wavelength_nm: np.ndarray,
    ne_cm3: float,
    Te_eV: float,
    Ti_eV: float = 0.1,
    probe_wavelength_nm: float = 532.0,
    remove_iaw_region_nm: tuple[float, float] = (531.0, 533.0),
    noise_std: float = 0.02,
    normalize: bool = True,
) -> np.ndarray:
    if not PLASMAPY_AVAILABLE:
        raise RuntimeError("PlasmaPy is not available. Install plasmapy + astropy.")

    probe_vec = np.array([0.0, 1.0, 0.0])
    scatter_vec = np.array([1.0, 0.0, 0.0])

    wl = wavelength_nm * u.nm
    probe_wl = probe_wavelength_nm * u.nm

    # ✅ All keyword args (works across many PlasmaPy versions)
    out = thomson.spectral_density(
        wavelengths=wl,
        probe_wavelength=probe_wl,
        n=ne_cm3 * u.cm**-3,
        T_e=Te_eV * u.eV,
        T_i=Ti_eV * u.eV,
        probe_vec=probe_vec,
        scatter_vec=scatter_vec,
    )

    # PlasmaPy versions differ: sometimes returns (alpha, S_kw), sometimes dict-like
    if isinstance(out, tuple) and len(out) >= 2:
        alpha, S_kw = out[0], out[1]
        spec = np.array(S_kw.value, dtype=np.float64)
    elif isinstance(out, dict):
        spec = np.array(out["spectral_density"].value, dtype=np.float64)
    else:
        # last-resort: try attribute access
        spec = np.array(out.spectral_density.value, dtype=np.float64)

    # Remove IAW region
    lo, hi = remove_iaw_region_nm
    mask = (wavelength_nm >= lo) & (wavelength_nm <= hi)
    spec[mask] = 0.0

    if normalize:
        mx = np.max(np.abs(spec))
        if mx > 0:
            spec = spec / mx

    if noise_std and noise_std > 0:
        spec = spec + np.random.normal(0.0, noise_std, size=spec.shape)

    return spec.astype(np.float32)


# ----------------------------
# Dataset generator
# ----------------------------

def generate_ts_dataset(
    n_samples: int = 10_000,
    n_bins: int = 512,
    nm_per_bin: float = 0.0388,
    center_nm: float = 532.0,
    ne_log10_range: tuple[float, float] = (14.5, 17.5),
    Te_range_eV: tuple[float, float] = (0.1, 30.0),
    theta_deg: float = 90.0,
    lambda0_nm_for_k: float = 532.0,
    exclude_lambda_param_gt: float = 3.0,
    rng_seed: int | None = 11,
    # Noise parameters (tune to match your instrument)
    noncollective_noise_std_counts: float = 102.5,
    collective_noise_std_relative: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Generate a mixed dataset covering both regimes.

    Regime rule (as in the paper):
      lam_param < 1          => non-collective (Gaussian)
      1 <= lam_param < 3     => collective (PlasmaPy)
      lam_param >= 3         => discard

    Returns:
      X: float32 spectra (n_samples, n_bins)
      y: float32 labels  (n_samples, 2) = [ne_cm^-3, Te_eV]
      meta: dict with regime flags, lam_param, and counts per regime
    """
    if rng_seed is not None:
        np.random.seed(rng_seed)

    wl_nm = make_wavelength_axis_nm(n_bins=n_bins, nm_per_bin=nm_per_bin, center_nm=center_nm)

    X_list = []
    y_list = []
    lam_list = []
    is_collective_list = []

    # Keep sampling until we have n_samples accepted
    while len(X_list) < n_samples:
        # Sample ne log-uniform, Te uniform
        ne_log10 = np.random.uniform(ne_log10_range[0], ne_log10_range[1])
        ne_cm3 = 10.0 ** ne_log10
        Te_eV = np.random.uniform(Te_range_eV[0], Te_range_eV[1])

        lam_param = scattering_parameter_lambda(ne_cm3, Te_eV, lambda0_nm=lambda0_nm_for_k, theta_deg=theta_deg)

        # Exclude unphysical/highly collective beyond experimental relevance (paper excludes >3)
        if lam_param >= exclude_lambda_param_gt:
            continue

        if lam_param < 1.0:
            spec = noncollective_gaussian_spectrum(
                wl_nm, ne_cm3, Te_eV,
                noise_std_counts=noncollective_noise_std_counts,
                apply_notch=True,
                center_nm=center_nm,
            )
            is_collective = False
        else:
            # Collective region (requires PlasmaPy)
            spec = collective_plasmapy_spectrum(
                wl_nm, ne_cm3, Te_eV,
                probe_wavelength_nm=center_nm,
                noise_std=collective_noise_std_relative,
                normalize=True,
            )
            is_collective = True

        X_list.append(spec)
        y_list.append([ne_cm3, Te_eV])
        lam_list.append(lam_param)
        is_collective_list.append(is_collective)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    lam_arr = np.array(lam_list, dtype=np.float32)
    is_collective_arr = np.array(is_collective_list, dtype=bool)

    meta = {
        "wavelength_nm": wl_nm.astype(np.float32),
        "lambda_param": lam_arr,
        "is_collective": is_collective_arr,
        "n_collective": int(is_collective_arr.sum()),
        "n_noncollective": int((~is_collective_arr).sum()),
        "plasmapy_available": PLASMAPY_AVAILABLE,
    }
    return X, y, meta


def save_dataset(prefix: str, X: np.ndarray, y: np.ndarray, meta: dict) -> None:
    """
    Save to .npy/.npz files.
    """
    np.save(prefix + "_X.npy", X)
    np.save(prefix + "_y.npy", y)
    np.savez(prefix + "_meta.npz", **{k: v for k, v in meta.items() if isinstance(v, np.ndarray)})


# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    X, y, meta = generate_ts_dataset(
        n_samples=2000,                      # start smaller, then scale up
        noncollective_noise_std_counts=102.5,
        collective_noise_std_relative=0.02,
        rng_seed=11
    )

    print("Done.")
    print("X:", X.shape, "y:", y.shape)
    print("Collective:", meta["n_collective"], "Non-collective:", meta["n_noncollective"])
    print("PlasmaPy available:", meta["plasmapy_available"])

    save_dataset("ts_synth", X, y, meta)