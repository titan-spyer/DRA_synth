"""Multi-mode (TE_111^y + TE_113^y) Dielectric Waveguide Model (DWM) solver,
air-gap detuning model, far-field radiation pattern solver, and LHS dataset generator.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import qmc

C0 = 2.99792458e8  # Speed of light in vacuum (m/s)
FREQ_GRID_GHZ = np.linspace(3.0, 8.0, 101)
FINE_FREQ_GHZ = np.linspace(3.0, 8.0, 1001)

PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "W_mm": (8.0, 26.0),
    "L_mm": (8.0, 26.0),
    "H_mm": (4.0, 20.0),
    "er": (8.0, 22.0),
    "slot_ratio": (0.35, 0.78),
}


def _solve_te_mode(
    w_m: float,
    l_m: float,
    h_m: float,
    eps_eff: float,
    m_z: int,
) -> Tuple[float, float]:
    """Solve DWM transcendental equation for TE_{11,m_z}^y mode (m_z = 1 or 3).

    Returns:
        Tuple of (resonant_frequency_ghz, radiation_quality_factor).
    """
    kx = np.pi / w_m
    kz = m_z * np.pi / (2.0 * h_m)
    kx2_kz2 = kx**2 + kz**2

    ky_radicand_limit = np.sqrt((eps_eff - 1.0) * kx2_kz2)
    ky_tan_limit = np.pi / l_m
    ky_max = min(ky_tan_limit, ky_radicand_limit)

    def char_eq(ky: float) -> float:
        k0_sq = (kx2_kz2 + ky**2) / eps_eff
        radicand = max((eps_eff - 1.0) * k0_sq - ky**2, 0.0)
        return ky * np.tan(0.5 * ky * l_m) - np.sqrt(radicand)

    eps_margin = 1e-6 * ky_max
    ky = brentq(char_eq, eps_margin, ky_max - eps_margin, xtol=1e-10, rtol=1e-10)

    k0 = np.sqrt((kx2_kz2 + ky**2) / eps_eff)
    f0_ghz = (C0 * k0) / (2.0 * np.pi * 1e9)

    sin_half = np.sin(0.5 * ky * l_m)
    sinc_full = np.sin(ky * l_m) / (ky * l_m)
    q_rad = (
        (3.0 * np.pi / 128.0)
        * (eps_eff / (eps_eff - 1.0) ** 2)
        * (w_m * l_m * h_m * (kx**2) * (ky**2) * (kz**2) * kx2_kz2)
        / ((k0**5) * (sin_half**2))
        * (1.0 + sinc_full)
    )
    return float(f0_ghz), float(q_rad)


def _compute_s11_and_bw(
    freqs_ghz: np.ndarray,
    f0_111: float,
    q_111: float,
    beta_111: float,
    f0_113: float,
    q_113: float,
    beta_113: float,
) -> Tuple[np.ndarray, float]:
    """Compute coupled dual-mode S11 (dB) on freqs_ghz and -10 dB bandwidth (MHz)."""

    def eval_s11(f_arr: np.ndarray) -> np.ndarray:
        det_111 = (f_arr / f0_111) - (f0_111 / f_arr)
        det_113 = (f_arr / f0_113) - (f0_113 / f_arr)
        z_111 = beta_111 / (1.0 + 1j * q_111 * det_111)
        z_113 = beta_113 / (1.0 + 1j * q_113 * det_113)
        z_norm = z_111 + z_113
        gamma = (z_norm - 1.0) / (z_norm + 1.0)
        return np.maximum(20.0 * np.log10(np.maximum(np.abs(gamma), 1e-3)), -45.0)

    s11_grid = eval_s11(freqs_ghz)
    s11_fine = eval_s11(FINE_FREQ_GHZ)

    # Extract contiguous -10 dB intervals with linear interpolation at crossings
    below = s11_fine <= -10.0
    if not np.any(below):
        return s11_grid, 0.0

    intervals = []
    n = len(FINE_FREQ_GHZ)
    i = 0
    while i < n:
        if not below[i]:
            i += 1
            continue
        start = i
        while i < n and below[i]:
            i += 1
        end = i - 1

        if start > 0:
            s0, s1 = s11_fine[start - 1], s11_fine[start]
            frac = (-10.0 - s0) / (s1 - s0) if abs(s1 - s0) > 1e-12 else 0.5
            f_low = FINE_FREQ_GHZ[start - 1] + frac * (
                FINE_FREQ_GHZ[start] - FINE_FREQ_GHZ[start - 1]
            )
        else:
            f_low = FINE_FREQ_GHZ[0]

        if end < n - 1:
            s0, s1 = s11_fine[end], s11_fine[end + 1]
            frac = (-10.0 - s0) / (s1 - s0) if abs(s1 - s0) > 1e-12 else 0.5
            f_high = FINE_FREQ_GHZ[end] + frac * (
                FINE_FREQ_GHZ[end + 1] - FINE_FREQ_GHZ[end]
            )
        else:
            f_high = FINE_FREQ_GHZ[-1]

        intervals.append((float(f_low), float(f_high)))

    # Select the passband containing f0_111, or the widest passband if mode-shifted
    chosen = None
    for f_lo, f_hi in intervals:
        if f_lo <= f0_111 <= f_hi:
            chosen = (f_lo, f_hi)
            break
    if chosen is None:
        chosen = max(intervals, key=lambda iv: iv[1] - iv[0])

    bw_mhz = max(0.0, (chosen[1] - chosen[0]) * 1000.0)
    return s11_grid, float(bw_mhz)


def solve_rdra_dwm(
    W_mm: float,
    L_mm: float,
    H_mm: float,
    er: float,
    slot_ratio: float = 0.55,
    air_gap_mm: float = 0.0,
) -> Tuple[float, float, float, float, np.ndarray]:
    """Solve coupled TE_111^y + TE_113^y modes of a ground-plane Rectangular DRA.

    Args:
        W_mm: Resonator width along x-axis in mm.
        L_mm: Resonator length along y-axis in mm.
        H_mm: Resonator height above ground plane along z-axis in mm.
        er: Relative permittivity of the ceramic block.
        slot_ratio: Normalized coupling slot length (L_slot / W).
        air_gap_mm: Adhesive bonding air-gap thickness g in mm (default 0.0).

    Returns:
        Tuple of (f0_111, f0_113, q_111, bw_mhz, s11_db).
    """
    w_mm = float(W_mm)
    l_mm = float(L_mm)
    h_mm = float(H_mm)
    eps_r = float(er)
    sr = float(slot_ratio)
    g = max(0.0, float(air_gap_mm))

    # Effective permittivity accounting for series adhesive air gap
    eps_eff = (eps_r * (h_mm + g)) / (h_mm + eps_r * g) if g > 0.0 else eps_r

    w_m = w_mm * 1e-3
    l_m = l_mm * 1e-3
    h_m = h_mm * 1e-3

    f0_111, q_111 = _solve_te_mode(w_m, l_m, h_m, eps_eff, m_z=1)
    f0_113, q_113 = _solve_te_mode(w_m, l_m, h_m, eps_eff, m_z=3)

    # Aperture-slot coupling factors for TE_111^y and TE_113^y
    beta_111 = (
        ((sr / 0.56) ** 2.2)
        * ((eps_eff / 12.0) ** 0.18)
        * ((w_mm / (2.0 * h_mm)) ** 0.12)
    )
    aspect_factor = min(h_mm / w_mm, 1.5) / 1.5
    beta_113 = beta_111 * (0.52 + 0.38 * aspect_factor)

    s11_db, bw_mhz = _compute_s11_and_bw(
        FREQ_GRID_GHZ,
        f0_111,
        q_111,
        beta_111,
        f0_113,
        q_113,
        beta_113,
    )
    return f0_111, f0_113, q_111, bw_mhz, s11_db


def compute_far_field_patterns(
    W_mm: float,
    L_mm: float,
    H_mm: float,
    f0_ghz: float,
    ground_size_mm: float = 60.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute E-plane (phi=0) and H-plane (phi=90) radiation gain patterns (dBi).

    Models the TE_111^y short magnetic dipole (y-oriented) over a finite ground plane.

    Returns:
        Tuple of (theta_deg [-180..180], e_plane_dbi, h_plane_dbi, peak_gain_dbi).
    """
    theta_deg = np.linspace(-180.0, 180.0, 361)
    theta_rad = np.deg2rad(theta_deg)

    lam0_mm = (C0 / (max(f0_ghz, 0.5) * 1e9)) * 1e3
    k0_mm = 2.0 * np.pi / lam0_mm

    def _pattern_power(th: np.ndarray, phi: float) -> np.ndarray:
        # Short magnetic dipole along y-axis: |sin(psi)|^2 = 1 - sin^2(theta)*sin^2(phi)
        sin_psi_sq = np.maximum(1.0 - (np.sin(th) ** 2) * (np.sin(phi) ** 2), 1e-4)

        # Dielectric aperture tapering & finite ground-plane diffraction envelope
        aperture_factor = (
            np.cos(0.22 * k0_mm * W_mm * np.sin(th) * np.cos(phi))
            * np.cos(0.18 * k0_mm * L_mm * np.sin(th) * np.sin(phi))
        ) ** 2

        # Ground-plane edge diffraction: smooth transition at |theta|=90 deg
        gnd_elec = np.clip(ground_size_mm / lam0_mm, 0.5, 3.0)
        back_suppression = 0.035 / gnd_elec  # ~ -15 to -19 dB backlobe
        hemi_mask = np.where(
            np.abs(th) <= np.pi / 2.0,
            0.12 + 0.88 * np.maximum(np.cos(th), 0.0) ** 0.45,
            back_suppression * (0.25 + 0.75 * np.cos(th) ** 2),
        )
        return np.maximum(sin_psi_sq * np.maximum(aperture_factor, 0.08) * hemi_mask, 1e-5)

    # Numerically integrate 3D pattern for physical directivity D_0
    th_grid = np.linspace(0.0, np.pi, 181)
    ph_grid = np.linspace(0.0, 2.0 * np.pi, 73)
    th_mesh, ph_mesh = np.meshgrid(th_grid, ph_grid, indexing="ij")
    u_3d = _pattern_power(th_mesh, ph_mesh)
    # Wait: _pattern_power expects scalar/array phi; ph_mesh works elementwise
    p_rad_int = np.trapezoid(
        np.trapezoid(u_3d * np.sin(th_mesh), th_grid, axis=0), ph_grid, axis=0
    )
    directivity = (4.0 * np.pi * np.max(u_3d)) / max(float(p_rad_int), 1e-12)
    rad_efficiency = 0.94  # Typical low-loss ceramic DRA efficiency
    peak_gain_dbi = float(10.0 * np.log10(directivity * rad_efficiency))

    u_e = _pattern_power(theta_rad, 0.0)
    u_h = _pattern_power(theta_rad, np.pi / 2.0)

    e_plane_dbi = peak_gain_dbi + 10.0 * np.log10(u_e / np.max(u_e))
    h_plane_dbi = peak_gain_dbi + 10.0 * np.log10(u_h / np.max(u_h))

    return theta_deg, e_plane_dbi, h_plane_dbi, peak_gain_dbi


def generate_dataset(
    n_samples: int = 4000,
    save_path: str = "data/dra_dataset.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate LHS dataset of valid multi-mode (TE_111^y + TE_113^y) RDRA designs."""
    keys = list(PARAM_BOUNDS.keys())
    lower = np.array([PARAM_BOUNDS[k][0] for k in keys])
    upper = np.array([PARAM_BOUNDS[k][1] for k in keys])

    sampler = qmc.LatinHypercube(d=len(keys), seed=seed)
    records = []
    batch_size = max(int(n_samples * 1.5), 4000)

    while len(records) < n_samples:
        unit_samples = sampler.random(n=batch_size)
        scaled = qmc.scale(unit_samples, lower, upper)
        for row in scaled:
            w_mm, l_mm, h_mm, er, slot_ratio = row
            f0_111, f0_113, q_111, bw_mhz, s11_db = solve_rdra_dwm(
                w_mm, l_mm, h_mm, er, slot_ratio, air_gap_mm=0.0
            )
            if 3.2 <= f0_111 <= 7.8 and bw_mhz > 60.0:
                entry = {
                    "W_mm": float(w_mm),
                    "L_mm": float(l_mm),
                    "H_mm": float(h_mm),
                    "er": float(er),
                    "slot_ratio": float(slot_ratio),
                    "f0_111": f0_111,
                    "f0_113": f0_113,
                    "q_111": q_111,
                    "bw_mhz": bw_mhz,
                    "s11_min_db": float(np.min(s11_db)),
                }
                for idx in range(len(FREQ_GRID_GHZ)):
                    entry[f"s11_{idx}"] = float(s11_db[idx])
                records.append(entry)
                if len(records) >= n_samples:
                    break

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    print("Generating 4,000 valid multi-mode Rectangular DRA samples via DWM + LHS...")
    dataset = generate_dataset(n_samples=4000, save_path="data/dra_dataset.csv")
    print(f"Saved {len(dataset)} samples to data/dra_dataset.csv")
    print(
        dataset[["W_mm", "L_mm", "H_mm", "er", "slot_ratio", "f0_111", "f0_113", "q_111", "bw_mhz", "s11_min_db"]]
        .describe()
        .round(3)
    )
