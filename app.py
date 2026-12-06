"""DRA-Synth: Research-Grade Multi-Mode Inverse RDRA Engineering Studio."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dwm_physics import (
    C0,
    FREQ_GRID_GHZ,
    compute_far_field_patterns,
    solve_rdra_dwm,
)
from src.train_tnn import ForwardNet, InverseNet, synthesize_constrained_geometry

COMMERCIAL_MATERIALS: Dict[str, Optional[float]] = {
    "Continuous AI Optimal (Unconstrained)": None,
    "Alumina 99.5% (εr = 9.8)": 9.8,
    "Rogers RO3010 (εr = 10.2)": 10.2,
    "Rogers TMM13i (εr = 12.85)": 12.85,
    "Barium Titanate Composite (εr = 20.0)": 20.0,
}


def construct_target_s11(
    design_mode: str,
    f0_ghz: float,
    bw_mhz: float,
    depth_db: float,
    f2_ghz: float = 6.40,
    freqs_ghz: np.ndarray = FREQ_GRID_GHZ,
) -> np.ndarray:
    """Construct physically realizable Lorentzian target S11 curve (dB)."""
    r0 = 10.0 ** (depth_db / 20.0)
    beta_t = (1.0 - r0) / (1.0 + r0)
    delta_num = (1.0 + beta_t) ** 2 - 10.0 * (1.0 - beta_t) ** 2

    if design_mode == "Single-Band / Wideband Mode-Merged":
        q_t = (f0_ghz * 1000.0 / bw_mhz) * (np.sqrt(max(delta_num, 1e-6)) / 3.0)
        detuning = (freqs_ghz / f0_ghz) - (f0_ghz / freqs_ghz)
        gamma = ((1.0 - beta_t) + 1j * q_t * detuning) / (
            (1.0 + beta_t) + 1j * q_t * detuning
        )
        return np.maximum(20.0 * np.log10(np.maximum(np.abs(gamma), 1e-3)), -45.0)

    # Dual-Band 5G Synthesis: combine two coupled Lorentzian resonances
    band_bw = max(bw_mhz * 0.5, 120.0)
    q1 = (f0_ghz * 1000.0 / band_bw) * (np.sqrt(max(delta_num, 1e-6)) / 3.0)
    q2 = (f2_ghz * 1000.0 / band_bw) * (np.sqrt(max(delta_num, 1e-6)) / 3.0)
    det1 = (freqs_ghz / f0_ghz) - (f0_ghz / freqs_ghz)
    det2 = (freqs_ghz / f2_ghz) - (f2_ghz / freqs_ghz)
    z_norm = (1.0 / (1.0 + 1j * q1 * det1)) * ((1.0 - r0) / (1.0 + r0)) + (
        1.0 / (1.0 + 1j * q2 * det2)
    ) * ((1.0 - r0) / (1.0 + r0))
    gamma = (z_norm - 1.0) / (z_norm + 1.0)
    return np.maximum(20.0 * np.log10(np.maximum(np.abs(gamma), 1e-3)), -45.0)


@st.cache_resource
def load_models(
    models_dir: str = "models",
) -> Tuple[ForwardNet, InverseNet, Dict[str, object]]:
    """Load trained Tandem NN weights and Min-Max scaler metadata."""
    scaler_path = os.path.join(models_dir, "scaler.json")
    fwd_path = os.path.join(models_dir, "forward_net.pth")
    inv_path = os.path.join(models_dir, "inverse_net.pth")

    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler = json.load(f)

    fwd_net = ForwardNet()
    fwd_net.load_state_dict(torch.load(fwd_path, map_location="cpu", weights_only=True))
    fwd_net.eval()

    inv_net = InverseNet()
    inv_net.load_state_dict(torch.load(inv_path, map_location="cpu", weights_only=True))
    inv_net.eval()

    return fwd_net, inv_net, scaler


@st.cache_data(show_spinner=False)
def run_monte_carlo_yield(
    w_mm: float,
    l_mm: float,
    h_mm: float,
    er: float,
    slot_ratio: float,
    target_f0_ghz: float,
    target_bw_mhz: float,
    n_trials: int = 300,
    seed: int = 2026,
) -> Dict[str, object]:
    """Run 300-sample Monte Carlo tolerance & adhesive air-gap sensitivity analysis."""
    rng = np.random.default_rng(seed)
    dw = rng.normal(0.0, 0.08, size=n_trials)
    dl = rng.normal(0.0, 0.08, size=n_trials)
    dh = rng.normal(0.0, 0.08, size=n_trials)
    gaps = rng.uniform(0.0, 0.06, size=n_trials)

    s11_curves = np.zeros((n_trials, len(FREQ_GRID_GHZ)), dtype=np.float64)
    f0_shifts_mhz = np.zeros(n_trials, dtype=np.float64)
    bws_mhz = np.zeros(n_trials, dtype=np.float64)

    nom_f0, _, _, _, _ = solve_rdra_dwm(w_mm, l_mm, h_mm, er, slot_ratio, air_gap_mm=0.0)
    target_idx = int(np.argmin(np.abs(FREQ_GRID_GHZ - target_f0_ghz)))
    req_bw = 0.85 * target_bw_mhz
    passed = 0

    for i in range(n_trials):
        wi = max(w_mm + dw[i], 4.0)
        li = max(l_mm + dl[i], 4.0)
        hi = max(h_mm + dh[i], 2.0)
        gi = float(gaps[i])
        f0_i, _, _, bw_i, s11_i = solve_rdra_dwm(
            wi, li, hi, er, slot_ratio, air_gap_mm=gi
        )
        s11_curves[i] = s11_i
        f0_shifts_mhz[i] = (f0_i - nom_f0) * 1000.0
        bws_mhz[i] = bw_i

        # Sample passes if it stays matched at target_f0 and retains >=85% of target BW
        if bw_i >= req_bw and s11_i[target_idx] <= -10.0:
            passed += 1

    return {
        "yield_pct": 100.0 * passed / n_trials,
        "mean_shift_mhz": float(np.mean(f0_shifts_mhz)),
        "std_shift_mhz": float(np.std(f0_shifts_mhz)),
        "min_bw_mhz": float(np.min(bws_mhz)),
        "s11_min": s11_curves.min(axis=0),
        "s11_max": s11_curves.max(axis=0),
        "s11_mean": s11_curves.mean(axis=0),
    }


def generate_hfss_pyaedt_script(
    w_mm: float,
    l_mm: float,
    h_mm: float,
    er: float,
    slot_ratio: float,
    f0_ghz: float,
) -> str:
    """Generate a ready-to-run Ansys HFSS PyAEDT script for the synthesized RDRA."""
    slot_len_mm = slot_ratio * w_mm
    slot_width_mm = round(max(0.8, 0.06 * l_mm), 3)
    lam0_mm = (C0 / (max(f0_ghz, 1.0) * 1e9)) * 1e3
    air_pad_mm = round(max(lam0_mm / 4.0, 15.0), 2)
    gnd_size_mm = round(max(w_mm, l_mm) * 2.5, 2)
    sub_h_mm = 1.6
    # Approximate 50-ohm microstrip width on FR4 (er=4.4, h=1.6 mm)
    ms_width_mm = 3.05

    return f'''"""Auto-generated Ansys HFSS PyAEDT Model — DRA-Synth Export."""

import pyaedt

# Synthesized RDRA & Feed Parameters (mm)
W_MM = {w_mm:.4f}
L_MM = {l_mm:.4f}
H_MM = {h_mm:.4f}
ER_DRA = {er:.4f}
SLOT_RATIO = {slot_ratio:.4f}
SLOT_LEN_MM = {slot_len_mm:.4f}
SLOT_W_MM = {slot_width_mm:.4f}

SUB_SIZE_MM = {gnd_size_mm:.2f}
SUB_H_MM = {sub_h_mm:.2f}
MS_WIDTH_MM = {ms_width_mm:.2f}
AIR_PAD_MM = {air_pad_mm:.2f}

hfss = pyaedt.Hfss(
    projectname="DRA_Synth_RDRA",
    designname="RDRA_TE111_TE113",
    solution_type="Modal",
    non_graphical=False,
)
hfss.modeler.model_units = "mm"

# Custom dielectric material for the DRA block
dra_mat = hfss.materials.add_material("DRA_Ceramic_Custom")
dra_mat.permittivity = ER_DRA
dra_mat.dielectric_loss_tangent = 0.001

# 1. FR4 Substrate (z from -SUB_H_MM to 0)
substrate = hfss.modeler.create_box(
    origin=[-SUB_SIZE_MM / 2, -SUB_SIZE_MM / 2, -SUB_H_MM],
    sizes=[SUB_SIZE_MM, SUB_SIZE_MM, SUB_H_MM],
    name="FR4_Substrate",
    material="FR4_epoxy",
)

# 2. Ground Plane at z = 0 with centered aperture coupling slot
gnd_sheet = hfss.modeler.create_rectangle(
    orientation="XY",
    origin=[-SUB_SIZE_MM / 2, -SUB_SIZE_MM / 2, 0.0],
    sizes=[SUB_SIZE_MM, SUB_SIZE_MM],
    name="Ground_Plane",
)
slot_cut = hfss.modeler.create_rectangle(
    orientation="XY",
    origin=[-SLOT_LEN_MM / 2, -SLOT_W_MM / 2, 0.0],
    sizes=[SLOT_LEN_MM, SLOT_W_MM],
    name="Coupling_Slot",
)
hfss.modeler.subtract(gnd_sheet, [slot_cut], keep_originals=False)
hfss.assign_perfecte_to_sheets(["Ground_Plane"])

# 3. 50-ohm Microstrip Feedline on bottom of FR4 (z = -SUB_H_MM)
feed_len = SUB_SIZE_MM / 2 + L_MM * 0.25
feedline = hfss.modeler.create_rectangle(
    orientation="XY",
    origin=[-MS_WIDTH_MM / 2, -SUB_SIZE_MM / 2, -SUB_H_MM],
    sizes=[MS_WIDTH_MM, feed_len],
    name="Microstrip_Feed",
)
hfss.assign_perfecte_to_sheets(["Microstrip_Feed"])

# 4. Rectangular Dielectric Resonator Block (z = 0 to H_MM)
dra_block = hfss.modeler.create_box(
    origin=[-W_MM / 2, -L_MM / 2, 0.0],
    sizes=[W_MM, L_MM, H_MM],
    name="RDRA_Block",
    material="DRA_Ceramic_Custom",
)

# 5. Wave Port at microstrip edge (y = -SUB_SIZE_MM / 2)
port_sheet = hfss.modeler.create_rectangle(
    orientation="XZ",
    origin=[-MS_WIDTH_MM * 2.5, -SUB_SIZE_MM / 2, -SUB_H_MM],
    sizes=[MS_WIDTH_MM * 5.0, SUB_H_MM * 4.0],
    name="Wave_Port_Sheet",
)
hfss.wave_port(assignment=port_sheet.name, name="P1", renormalize=True, impedance=50.0)

# 6. Radiation Boundary Airbox
air_xy = SUB_SIZE_MM + 2 * AIR_PAD_MM
air_z = H_MM + SUB_H_MM + 2 * AIR_PAD_MM
airbox = hfss.modeler.create_box(
    origin=[-air_xy / 2, -air_xy / 2, -SUB_H_MM - AIR_PAD_MM],
    sizes=[air_xy, air_xy, air_z],
    name="Radiation_Airbox",
    material="air",
)
hfss.assign_radiation_boundary_to_objects(["Radiation_Airbox"])

# 7. Modal Setup & Interpolating Sweep (3.0 - 8.0 GHz)
setup = hfss.create_setup("RDRA_Setup")
setup.props["Frequency"] = f"{f0_ghz:.3f}GHz"
setup.props["MaximumPasses"] = 14
setup.create_sweep(
    name="Sweep_3_8GHz",
    sweep_type="Interpolating",
    start_frequency="3.0GHz",
    stop_frequency="8.0GHz",
    step_size="0.05GHz",
)

hfss.save_project()
print("HFSS project created successfully. Run setup.analyze() to simulate.")
'''


def build_s11_comparison_figure(
    freqs_ghz: np.ndarray,
    target_s11: np.ndarray,
    surrogate_s11: np.ndarray,
    verified_s11: np.ndarray,
) -> go.Figure:
    """Create S11 comparison figure with non-overlapping horizontal legend above plot."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=target_s11,
            mode="lines",
            name="Target S11",
            line=dict(color="#94a3b8", width=2.4, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=surrogate_s11,
            mode="lines",
            name="Tandem NN Surrogate",
            line=dict(color="#38bdf8", width=2.4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=verified_s11,
            mode="lines",
            name="DWM Multi-Mode Verification",
            line=dict(color="#10b981", width=3.2),
        )
    )
    fig.add_hline(
        y=-10.0,
        line_dash="dashdot",
        line_color="#f59e0b",
        annotation_text="-10 dB Threshold",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title=dict(
            text="Return Loss (S11) Synthesis vs. Multi-Mode DWM Verification",
            y=0.97,
            x=0.0,
            xanchor="left",
            yanchor="top",
        ),
        xaxis_title="Frequency (GHz)",
        yaxis_title="Return Loss S11 (dB)",
        yaxis=dict(range=[-42, 2]),
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        height=490,
        margin=dict(l=45, r=20, t=95, b=45),
    )
    return fig


def build_3d_dra_wireframe(
    w_mm: float,
    l_mm: float,
    h_mm: float,
    er: float,
    slot_ratio: float,
) -> go.Figure:
    """Create a 3D Plotly wireframe preview of the synthesized RDRA and coupling slot."""
    hx, hy = w_mm / 2.0, l_mm / 2.0
    vx = [-hx, hx, hx, -hx, -hx, hx, hx, -hx]
    vy = [-hy, -hy, hy, hy, -hy, -hy, hy, hy]
    vz = [0.0, 0.0, 0.0, 0.0, h_mm, h_mm, h_mm, h_mm]

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    edge_x, edge_y, edge_z = [], [], []
    for i, j in edges:
        edge_x.extend([vx[i], vx[j], None])
        edge_y.extend([vy[i], vy[j], None])
        edge_z.extend([vz[i], vz[j], None])

    fig = go.Figure()
    fig.add_trace(
        go.Mesh3d(
            x=vx,
            y=vy,
            z=vz,
            i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
            j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
            k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
            opacity=0.28,
            color="#38bdf8",
            name=f"Ceramic (εr={er:.2f})",
            showscale=False,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=edge_x,
            y=edge_y,
            z=edge_z,
            mode="lines",
            line=dict(color="#7dd3fc", width=4),
            name="RDRA Block",
        )
    )

    gx = max(w_mm, l_mm) * 0.9
    fig.add_trace(
        go.Scatter3d(
            x=[-gx, gx, gx, -gx, -gx],
            y=[-gx, -gx, gx, gx, -gx],
            z=[0.0, 0.0, 0.0, 0.0, 0.0],
            mode="lines",
            line=dict(color="#64748b", width=2, dash="dash"),
            name="Ground Plane",
        )
    )

    slot_len = slot_ratio * w_mm
    slot_w = max(0.8, 0.06 * l_mm)
    sx, sy = slot_len / 2.0, slot_w / 2.0
    fig.add_trace(
        go.Scatter3d(
            x=[-sx, sx, sx, -sx, -sx],
            y=[-sy, -sy, sy, sy, -sy],
            z=[0.05, 0.05, 0.05, 0.05, 0.05],
            mode="lines",
            line=dict(color="#f59e0b", width=5),
            name=f"Feed Slot ({slot_len:.2f} mm)",
        )
    )

    max_span = max(gx, h_mm) * 1.15
    fig.update_layout(
        title=dict(
            text=f"3D RDRA Preview ({w_mm:.2f} × {l_mm:.2f} × {h_mm:.2f} mm)",
            y=0.97,
            x=0.0,
            xanchor="left",
            yanchor="top",
        ),
        template="plotly_dark",
        scene=dict(
            xaxis=dict(title="W (mm)", range=[-max_span, max_span]),
            yaxis=dict(title="L (mm)", range=[-max_span, max_span]),
            zaxis=dict(title="H (mm)", range=[-2, max(h_mm * 1.35, max_span)]),
            aspectmode="cube",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
        ),
        height=490,
        margin=dict(l=10, r=10, t=90, b=10),
    )
    return fig


def build_mc_envelope_figure(
    freqs_ghz: np.ndarray,
    nominal_s11: np.ndarray,
    mc_res: Dict[str, object],
) -> go.Figure:
    """Create Plotly shaded Min/Max worst-case S11 Monte Carlo envelope chart."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=mc_res["s11_min"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=mc_res["s11_max"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.22)",
            line=dict(color="rgba(56, 189, 248, 0.55)", width=1.2),
            name="Min/Max Tolerance Envelope (300 runs)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=mc_res["s11_mean"],
            mode="lines",
            name="Monte Carlo Mean S11",
            line=dict(color="#38bdf8", width=2.4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=nominal_s11,
            mode="lines",
            name="Nominal Zero-Gap S11",
            line=dict(color="#10b981", width=2.8),
        )
    )
    fig.add_hline(
        y=-10.0,
        line_dash="dashdot",
        line_color="#f59e0b",
        annotation_text="-10 dB Yield Threshold",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title=dict(
            text="Worst-Case S11 Tolerance & Air-Gap Envelope (CNC ±0.08 mm, Gap 0–0.06 mm)",
            y=0.97,
            x=0.0,
            xanchor="left",
            yanchor="top",
        ),
        xaxis_title="Frequency (GHz)",
        yaxis_title="Return Loss S11 (dB)",
        yaxis=dict(range=[-42, 2]),
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=460,
        margin=dict(l=45, r=20, t=95, b=45),
    )
    return fig


def build_polar_pattern_figure(
    theta_deg: np.ndarray,
    pattern_dbi: np.ndarray,
    title: str,
    color: str,
    peak_gain_dbi: float,
) -> go.Figure:
    """Create interactive Plotly polar radiation pattern plot."""
    r_min = -25.0
    r_max = float(np.ceil(peak_gain_dbi + 2.0))
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            theta=theta_deg,
            r=np.clip(pattern_dbi, r_min, r_max),
            mode="lines",
            line=dict(color=color, width=2.8),
            fill="toself",
            fillcolor=color.replace(")", ", 0.18)").replace("rgb", "rgba")
            if color.startswith("rgb(")
            else None,
            name=title,
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        template="plotly_dark",
        polar=dict(
            radialaxis=dict(range=[r_min, r_max], ticksuffix=" dBi", angle=45),
            angularaxis=dict(direction="clockwise", rotation=90),
        ),
        height=420,
        margin=dict(l=40, r=40, t=65, b=35),
        showlegend=False,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="DRA-Synth | RF Engineering Studio",
        page_icon="📡",
        layout="wide",
    )

    st.title("📡 DRA-Synth: Multi-Mode Inverse RDRA Engineering Studio")
    st.caption(
        "Coupled TE₁₁₁ʸ + TE₁₁₃ʸ Dielectric Waveguide Model · Constrained Commercial Material "
        "Optimizer · Pre-Fabrication Yield & PyAEDT Export"
    )

    if not (
        os.path.exists("models/forward_net.pth")
        and os.path.exists("models/inverse_net.pth")
        and os.path.exists("models/scaler.json")
    ):
        st.error(
            "Model artifacts missing in `models/`. Run `python src/dwm_physics.py` "
            "and `python src/train_tnn.py` first."
        )
        return

    fwd_net, inv_net, scaler = load_models("models")

    # Sidebar Controls
    st.sidebar.header("Design Mode & RF Targets")
    design_mode = st.sidebar.radio(
        "Design Mode",
        options=["Single-Band / Wideband Mode-Merged", "Dual-Band 5G Synthesis"],
        index=0,
    )

    target_f0_ghz = st.sidebar.slider(
        "Target Center Frequency (GHz)",
        min_value=3.8,
        max_value=7.2,
        value=5.50,
        step=0.05,
    )

    target_f2_ghz = 6.40
    if design_mode == "Dual-Band 5G Synthesis":
        target_f2_ghz = st.sidebar.slider(
            "Target Secondary Band Frequency (GHz)",
            min_value=4.6,
            max_value=7.5,
            value=6.40,
            step=0.05,
        )

    target_bw_mhz = st.sidebar.slider(
        "Required -10 dB Bandwidth (MHz)",
        min_value=150,
        max_value=1400,
        value=650,
        step=10,
    )
    target_depth_db = st.sidebar.slider(
        "Target Return Loss Depth (dB)",
        min_value=-35,
        max_value=-15,
        value=-25,
        step=1,
    )

    st.sidebar.markdown("---")
    st.sidebar.header("Commercial Ceramic Lock")
    material_label = st.sidebar.selectbox(
        "Dielectric Material Constraint",
        options=list(COMMERCIAL_MATERIALS.keys()),
        index=0,
    )
    locked_er = COMMERCIAL_MATERIALS[material_label]

    # Target construction + Constrained Inverse Synthesis + Multi-Mode DWM Verification
    target_s11 = construct_target_s11(
        design_mode,
        target_f0_ghz,
        target_bw_mhz,
        target_depth_db,
        f2_ghz=target_f2_ghz,
    )
    s11_scale = float(scaler["s11_scale"])
    x_phys, surr_norm = synthesize_constrained_geometry(
        fwd_net,
        inv_net,
        target_s11 / s11_scale,
        scaler["x_min"],
        scaler["x_max"],
        locked_er=locked_er,
        steps=120,
    )
    surrogate_s11 = surr_norm * s11_scale
    w_mm, l_mm, h_mm, er_val, slot_ratio = [float(v) for v in x_phys]

    f0_111, f0_113, q_111, bw_mhz, verified_s11 = solve_rdra_dwm(
        w_mm, l_mm, h_mm, er_val, slot_ratio, air_gap_mm=0.0
    )

    f0_err_mhz = (f0_111 - target_f0_ghz) * 1000.0
    fbw_pct = 100.0 * (bw_mhz / 1000.0) / max(f0_111, 1e-6)
    mode_sep_ghz = f0_113 - f0_111

    tab1, tab2, tab3 = st.tabs(
        [
            "📐 Inverse Synthesis & 3D Geometry",
            "🛡️ Pre-Fabrication Tolerance & Yield",
            "📡 Far-Field Patterns & Ansys HFSS Export",
        ]
    )

    # ------------------------------------------------------------------ Tab 1
    with tab1:
        st.subheader("Synthesized Geometry & Multi-Mode Verification")
        r1 = st.columns(4)
        r1[0].metric("Width (W)", f"{w_mm:.2f} mm")
        r1[1].metric("Length (L)", f"{l_mm:.2f} mm")
        r1[2].metric("Height (H)", f"{h_mm:.2f} mm")
        r1[3].metric(
            "Permittivity (εr)",
            f"{er_val:.2f}",
            delta="LOCKED" if locked_er is not None else "AI Optimal",
            delta_color="off" if locked_er is not None else "normal",
        )

        r2 = st.columns(4)
        r2[0].metric("Slot Ratio (Ls/W)", f"{slot_ratio:.3f}")
        r2[1].metric(
            "Verified f0 Error",
            f"{f0_err_mhz:+.1f} MHz",
            delta=f"f₁₁₁ = {f0_111:.3f} GHz",
            delta_color="off",
        )
        r2[2].metric(
            "Verified -10 dB BW",
            f"{bw_mhz:.1f} MHz",
            delta=f"{fbw_pct:.1f}% FBW",
        )
        r2[3].metric(
            "Mode Separation (f₁₁₃ - f₁₁₁)",
            f"{mode_sep_ghz:.3f} GHz",
            delta=f"f₁₁₃ = {f0_113:.3f} GHz | Q₁₁₁ = {q_111:.1f}",
            delta_color="off",
        )

        c_left, c_right = st.columns([1.35, 1.0])
        with c_left:
            st.plotly_chart(
                build_s11_comparison_figure(
                    FREQ_GRID_GHZ, target_s11, surrogate_s11, verified_s11
                ),
                width="stretch",
            )
        with c_right:
            st.plotly_chart(
                build_3d_dra_wireframe(w_mm, l_mm, h_mm, er_val, slot_ratio),
                width="stretch",
            )

    # ------------------------------------------------------------------ Tab 2
    with tab2:
        st.subheader("Monte Carlo CNC Tolerance & Adhesive Air-Gap Yield Analysis (300 Runs)")
        mc_res = run_monte_carlo_yield(
            w_mm, l_mm, h_mm, er_val, slot_ratio, target_f0_ghz, target_bw_mhz
        )
        mc_cols = st.columns(3)
        mc_cols[0].metric(
            "First-Pass Fabrication Yield",
            f"{mc_res['yield_pct']:.1f}%",
            delta=f"Target ≥ {0.85 * target_bw_mhz:.0f} MHz BW at f₀",
            delta_color="off",
        )
        mc_cols[1].metric(
            "Mean Frequency Shift",
            f"{mc_res['mean_shift_mhz']:+.1f} MHz",
            delta=f"σ = {mc_res['std_shift_mhz']:.1f} MHz",
            delta_color="off",
        )
        mc_cols[2].metric(
            "Worst-Case Perturbed BW",
            f"{mc_res['min_bw_mhz']:.1f} MHz",
            delta="ΔW,ΔL,ΔH ~ N(0, 0.08 mm), g ~ U(0, 0.06 mm)",
            delta_color="off",
        )
        st.plotly_chart(
            build_mc_envelope_figure(FREQ_GRID_GHZ, verified_s11, mc_res),
            width="stretch",
        )

    # ------------------------------------------------------------------ Tab 3
    with tab3:
        st.subheader("TE₁₁₁ʸ Far-Field Radiation Patterns & Ansys HFSS Automation")
        theta_deg, e_plane_dbi, h_plane_dbi, peak_gain_dbi = compute_far_field_patterns(
            w_mm, l_mm, h_mm, f0_111
        )
        g_cols = st.columns(3)
        g_cols[0].metric("Estimated Peak Gain", f"{peak_gain_dbi:.2f} dBi")
        g_cols[1].metric("Primary Mode Resonance", f"{f0_111:.3f} GHz")
        g_cols[2].metric("Higher-Order TE₁₁₃ʸ Mode", f"{f0_113:.3f} GHz")

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.plotly_chart(
                build_polar_pattern_figure(
                    theta_deg,
                    e_plane_dbi,
                    "E-Plane Radiation Pattern (φ = 0°)",
                    "rgb(56, 189, 248)",
                    peak_gain_dbi,
                ),
                width="stretch",
            )
        with p_col2:
            st.plotly_chart(
                build_polar_pattern_figure(
                    theta_deg,
                    h_plane_dbi,
                    "H-Plane Radiation Pattern (φ = 90°)",
                    "rgb(16, 185, 129)",
                    peak_gain_dbi,
                ),
                width="stretch",
            )

        hfss_script = generate_hfss_pyaedt_script(
            w_mm, l_mm, h_mm, er_val, slot_ratio, f0_111
        )
        design_spec = {
            "design_mode": design_mode,
            "material_constraint": material_label,
            "targets": {
                "target_f0_ghz": target_f0_ghz,
                "target_f2_ghz": target_f2_ghz if design_mode == "Dual-Band 5G Synthesis" else None,
                "target_bw_mhz": target_bw_mhz,
                "target_depth_db": target_depth_db,
            },
            "synthesized_geometry": {
                "W_mm": round(w_mm, 5),
                "L_mm": round(l_mm, 5),
                "H_mm": round(h_mm, 5),
                "er": round(er_val, 5),
                "slot_ratio": round(slot_ratio, 5),
            },
            "dwm_verification": {
                "f0_111_ghz": round(f0_111, 5),
                "f0_113_ghz": round(f0_113, 5),
                "q_111": round(q_111, 4),
                "bw_mhz": round(bw_mhz, 3),
                "fbw_pct": round(fbw_pct, 3),
                "f0_error_mhz": round(f0_err_mhz, 3),
                "peak_gain_dbi": round(peak_gain_dbi, 3),
            },
        }

        dl1, dl2, _ = st.columns([1.2, 1.2, 2.6])
        with dl1:
            st.download_button(
                label="Download hfss_rdra_model.py",
                data=hfss_script,
                file_name="hfss_rdra_model.py",
                mime="text/x-python",
                width="stretch",
            )
        with dl2:
            st.download_button(
                label="Download Design Spec (JSON)",
                data=json.dumps(design_spec, indent=2),
                file_name=f"rdra_spec_{target_f0_ghz:.2f}GHz.json",
                mime="application/json",
                width="stretch",
            )

        with st.expander("Preview Generated Ansys HFSS (PyAEDT) Script", expanded=True):
            st.code(hfss_script, language="python")

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #94a3b8; font-size: 0.9rem; padding: 0.5rem 0;'>"
        "© 2026 <a href='https://titan-spyer.github.io/' target='_blank' rel='noopener noreferrer' "
        "style='color: #38bdf8; text-decoration: none; font-weight: 600;'>Satyabrata Behera</a>. "
        "All rights reserved. | Developed under the guidance of "
        "<a href='https://www.vssut.ac.in/department/faculty-profile/electronics-and-tele-communication/rasmita-sahu' "
        "target='_blank' rel='noopener noreferrer' style='color: #38bdf8; text-decoration: none; font-weight: 600;'>"
        "Dr. Rasmita Sahu</a>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
