"""Analytical Dielectric Waveguide Model (DWM) solver and LHS dataset generator for Rectangular DRAs."""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import qmc

C0 = 2.99792458e8  # Speed of light in vacuum (m/s)
FREQ_GRID_GHZ = np.linspace(3.0, 8.0, 101)

PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "W_mm": (10.0, 26.0),
    "L_mm": (10.0, 26.0),
    "H_mm": (4.0, 16.0),
    "er": (8.0, 22.0),
    "slot_ratio": (0.35, 0.75),
}


def solve_rdra_dwm(
    W_mm: float,
    L_mm: float,
    H_mm: float,
    er: float,
    slot_ratio: float = 0.55,
) -> Dict[str, object]:
    """Solve the fundamental TE_111^y mode of a ground-plane Rectangular DRA via DWM.

    Args:
        W_mm: Resonator width along x-axis in mm.
        L_mm: Resonator length along y-axis in mm.
        H_mm: Resonator height above ground plane along z-axis in mm.
        er: Relative permittivity (dielectric constant) of the resonator.
        slot_ratio: Normalized coupling slot length (L_slot / W).

    Returns:
        Dictionary containing resonant frequency (GHz), radiation Q-factor,
        coupling factor beta, -10 dB bandwidth (MHz), minimum S11 (dB),
        frequency grid (GHz), and 101-point S11 curve (dB).
    """
    w = float(W_mm) * 1e-3
    l = float(L_mm) * 1e-3
    h = float(H_mm) * 1e-3
    eps_r = float(er)
    sr = float(slot_ratio)

    kx = np.pi / w
    kz = np.pi / (2.0 * h)
    kx2_kz2 = kx**2 + kz**2

    # Upper bound for ky: min(pi / L, sqrt((er - 1) * (kx^2 + kz^2)))
    ky_radicand_limit = np.sqrt((eps_r - 1.0) * kx2_kz2)
    ky_tan_limit = np.pi / l
    ky_max = min(ky_tan_limit, ky_radicand_limit)

    def char_eq(ky: float) -> float:
        k0_sq = (kx2_kz2 + ky**2) / eps_r
        radicand = max((eps_r - 1.0) * k0_sq - ky**2, 0.0)
        return ky * np.tan(0.5 * ky * l) - np.sqrt(radicand)

    eps_margin = 1e-6 * ky_max
    ky = brentq(char_eq, eps_margin, ky_max - eps_margin, xtol=1e-10, rtol=1e-10)

    k0 = np.sqrt((kx2_kz2 + ky**2) / eps_r)
    f0_ghz = (C0 * k0) / (2.0 * np.pi * 1e9)

    # Radiation quality factor Q_rad from equivalent magnetic dipole moment on ground plane
    sin_half = np.sin(0.5 * ky * l)
    sinc_full = np.sin(ky * l) / (ky * l)
    q_rad = (
        (3.0 * np.pi / 128.0)
        * (eps_r / (eps_r - 1.0) ** 2)
        * (w * l * h * (kx**2) * (ky**2) * (kz**2) * kx2_kz2)
        / ((k0**5) * (sin_half**2))
        * (1.0 + sinc_full)
    )

    # Aperture-slot coupling factor beta (TE_111^y excitation via centered slot)
    beta = (
        ((sr / 0.56) ** 2.2)
        * ((eps_r / 12.0) ** 0.18)
        * ((w / (2.0 * h)) ** 0.12)
    )

    # Frequency-dependent return loss S11 (dB) across 3.0 - 8.0 GHz (101 points)
    detuning = (FREQ_GRID_GHZ / f0_ghz) - (f0_ghz / FREQ_GRID_GHZ)
    gamma = ((1.0 - beta) + 1j * q_rad * detuning) / (
        (1.0 + beta) + 1j * q_rad * detuning
    )
    mag_gamma = np.abs(gamma)
    s11_db = np.maximum(20.0 * np.log10(np.maximum(mag_gamma, 1e-3)), -45.0)

    # Analytical -10 dB impedance bandwidth (MHz) where |Gamma|^2 <= 0.1
    delta_sq_num = (1.0 + beta) ** 2 - 10.0 * (1.0 - beta) ** 2
    if delta_sq_num > 0.0:
        delta = np.sqrt(delta_sq_num) / (3.0 * q_rad)
        # Band-edge frequencies solving f/f0 - f0/f = +-delta
        f_low_ghz = 0.5 * f0_ghz * (-delta + np.sqrt(delta**2 + 4.0))
        f_high_ghz = 0.5 * f0_ghz * (delta + np.sqrt(delta**2 + 4.0))
        bw_mhz = max(0.0, (min(f_high_ghz, 8.0) - max(f_low_ghz, 3.0)) * 1000.0)
    else:
        bw_mhz = 0.0

    s11_min_db = float(np.maximum(20.0 * np.log10(max(abs(1.0 - beta) / (1.0 + beta), 1e-3)), -45.0))

    return {
        "f0_ghz": float(f0_ghz),
        "q_rad": float(q_rad),
        "beta": float(beta),
        "bw_mhz": float(bw_mhz),
        "s11_min_db": s11_min_db,
        "freqs_ghz": FREQ_GRID_GHZ.copy(),
        "s11_db": s11_db,
    }


def generate_dataset(
    n_samples: int = 3000,
    save_path: str = "data/dra_dataset.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a Latin Hypercube Sampling dataset of valid resonant RDRA designs.

    Args:
        n_samples: Number of valid resonant samples to generate.
        save_path: Output CSV file path.
        seed: Random seed for reproducible LHS sampling.

    Returns:
        DataFrame containing geometry inputs, scalar metrics, and 101 S11 points.
    """
    keys = list(PARAM_BOUNDS.keys())
    lower = np.array([PARAM_BOUNDS[k][0] for k in keys])
    upper = np.array([PARAM_BOUNDS[k][1] for k in keys])

    # Oversample with LHS in batches until n_samples valid designs are collected
    sampler = qmc.LatinHypercube(d=len(keys), seed=seed)
    records = []
    batch_size = max(int(n_samples * 2.5), 4000)

    while len(records) < n_samples:
        unit_samples = sampler.random(n=batch_size)
        scaled = qmc.scale(unit_samples, lower, upper)
        for row in scaled:
            w_mm, l_mm, h_mm, er, slot_ratio = row
            res = solve_rdra_dwm(w_mm, l_mm, h_mm, er, slot_ratio)
            if 3.3 <= res["f0_ghz"] <= 7.7 and res["bw_mhz"] > 50.0:
                entry = {
                    "W_mm": float(w_mm),
                    "L_mm": float(l_mm),
                    "H_mm": float(h_mm),
                    "er": float(er),
                    "slot_ratio": float(slot_ratio),
                    "f0_ghz": res["f0_ghz"],
                    "q_rad": res["q_rad"],
                    "beta": res["beta"],
                    "bw_mhz": res["bw_mhz"],
                    "s11_min_db": res["s11_min_db"],
                }
                s11_arr = res["s11_db"]
                for idx in range(len(FREQ_GRID_GHZ)):
                    entry[f"s11_{idx}"] = float(s11_arr[idx])
                records.append(entry)
                if len(records) >= n_samples:
                    break

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    print("Generating 3,000 valid Rectangular DRA samples via DWM + LHS...")
    dataset = generate_dataset(n_samples=3000, save_path="data/dra_dataset.csv")
    print(f"Saved {len(dataset)} samples to data/dra_dataset.csv")
    print(
        dataset[["W_mm", "L_mm", "H_mm", "er", "slot_ratio", "f0_ghz", "q_rad", "bw_mhz", "s11_min_db"]]
        .describe()
        .round(3)
    )
