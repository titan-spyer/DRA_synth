"""Interactive Streamlit engineering dashboard for DRA-Synth."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dwm_physics import FREQ_GRID_GHZ, solve_rdra_dwm
from src.train_tnn import ForwardNet, InverseNet


def construct_lorentzian_target(
    f0_ghz: float,
    bw_mhz: float,
    depth_db: float,
    freqs_ghz: np.ndarray = FREQ_GRID_GHZ,
) -> np.ndarray:
    """Construct an exact single-port Lorentzian S11 target curve (dB)."""
    r0 = 10.0 ** (depth_db / 20.0)
    beta_t = (1.0 - r0) / (1.0 + r0)
    delta_num = (1.0 + beta_t) ** 2 - 10.0 * (1.0 - beta_t) ** 2
    q_t = (f0_ghz * 1000.0 / bw_mhz) * (np.sqrt(max(delta_num, 1e-6)) / 3.0)

    detuning = (freqs_ghz / f0_ghz) - (f0_ghz / freqs_ghz)
    gamma = ((1.0 - beta_t) + 1j * q_t * detuning) / (
        (1.0 + beta_t) + 1j * q_t * detuning
    )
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


def synthesize_rdra(
    target_s11_db: np.ndarray,
    fwd_net: ForwardNet,
    inv_net: InverseNet,
    scaler: Dict[str, object],
) -> Tuple[Dict[str, float], np.ndarray]:
    """Run InverseNet inference and ForwardNet surrogate reconstruction."""
    s11_scale = float(scaler["s11_scale"])
    x_min = np.array(scaler["x_min"], dtype=np.float64)
    x_max = np.array(scaler["x_max"], dtype=np.float64)
    feature_cols = list(scaler["feature_cols"])

    y_tensor = torch.tensor(target_s11_db / s11_scale, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        x_norm = inv_net(y_tensor)
        surrogate_s11_scaled = fwd_net(x_norm)

    x_norm_np = x_norm.squeeze(0).numpy().astype(np.float64)
    x_phys = x_norm_np * (x_max - x_min) + x_min
    params = {name: float(val) for name, val in zip(feature_cols, x_phys)}
    surrogate_s11_db = surrogate_s11_scaled.squeeze(0).numpy().astype(np.float64) * s11_scale
    return params, surrogate_s11_db


def build_s11_comparison_figure(
    freqs_ghz: np.ndarray,
    target_s11: np.ndarray,
    surrogate_s11: np.ndarray,
    verified_s11: np.ndarray,
) -> go.Figure:
    """Create interactive Plotly comparison chart for Target, Surrogate, and DWM S11."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=target_s11,
            mode="lines",
            name="Target S11 (Lorentzian)",
            line=dict(color="#94a3b8", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=surrogate_s11,
            mode="lines",
            name="Tandem NN Surrogate S11",
            line=dict(color="#38bdf8", width=2.5, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=freqs_ghz,
            y=verified_s11,
            mode="lines",
            name="Exact DWM Physics Verification S11",
            line=dict(color="#10b981", width=3.2),
        )
    )
    fig.add_hline(
        y=-10.0,
        line_dash="dashdot",
        line_color="#f59e0b",
        annotation_text="-10 dB Impedance Bandwidth Threshold",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Return Loss (S11) Synthesis vs. Analytical DWM Verification",
        xaxis_title="Frequency (GHz)",
        yaxis_title="Return Loss S11 (dB)",
        yaxis=dict(range=[-42, 2]),
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=470,
        margin=dict(l=40, r=20, t=70, b=40),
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
    # 8 vertices of the dielectric resonator block sitting on z = 0
    vx = [-hx, hx, hx, -hx, -hx, hx, hx, -hx]
    vy = [-hy, -hy, hy, hy, -hy, -hy, hy, hy]
    vz = [0.0, 0.0, 0.0, 0.0, h_mm, h_mm, h_mm, h_mm]

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
        (4, 5), (5, 6), (6, 7), (7, 4),  # top
        (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
    ]
    edge_x, edge_y, edge_z = [], [], []
    for i, j in edges:
        edge_x.extend([vx[i], vx[j], None])
        edge_y.extend([vy[i], vy[j], None])
        edge_z.extend([vz[i], vz[j], None])

    fig = go.Figure()

    # Semi-transparent dielectric body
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
            name=f"Dielectric Block (er={er:.2f})",
            showscale=False,
        )
    )

    # Crisp wireframe edges
    fig.add_trace(
        go.Scatter3d(
            x=edge_x,
            y=edge_y,
            z=edge_z,
            mode="lines",
            line=dict(color="#7dd3fc", width=4),
            name="RDRA Wireframe",
        )
    )

    # Ground plane outline at z = 0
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

    # Centered coupling slot in ground plane (length = slot_ratio * W)
    slot_len = slot_ratio * w_mm
    slot_w = max(0.8, 0.06 * l_mm)
    sx = slot_len / 2.0
    sy = slot_w / 2.0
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
        title=f"3D RDRA Geometry Preview ({w_mm:.2f} × {l_mm:.2f} × {h_mm:.2f} mm)",
        template="plotly_dark",
        scene=dict(
            xaxis=dict(title="W (mm)", range=[-max_span, max_span]),
            yaxis=dict(title="L (mm)", range=[-max_span, max_span]),
            zaxis=dict(title="H (mm)", range=[-2, max(h_mm * 1.4, max_span)]),
            aspectmode="cube",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0),
        height=470,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="DRA-Synth | Inverse RDRA Synthesizer",
        page_icon="📡",
        layout="wide",
    )

    st.title("📡 DRA-Synth: AI-Driven Inverse Rectangular DRA Synthesizer")
    st.caption(
        "Tandem Neural Network inverse synthesis verified in real time by the analytical "
        "Dielectric Waveguide Model (TE₁₁₁ʸ mode, 3.0–8.0 GHz)."
    )

    if not (
        os.path.exists("models/forward_net.pth")
        and os.path.exists("models/inverse_net.pth")
        and os.path.exists("models/scaler.json")
    ):
        st.error(
            "Trained model artifacts not found in `models/`. Run `python src/dwm_physics.py` "
            "and `python src/train_tnn.py` first."
        )
        return

    fwd_net, inv_net, scaler = load_models("models")

    # Sidebar target specification controls
    st.sidebar.header("Target RF Specifications")
    target_f0_ghz = st.sidebar.slider(
        "Target Center Frequency (GHz)",
        min_value=3.8,
        max_value=7.2,
        value=5.5,
        step=0.05,
    )
    target_bw_mhz = st.sidebar.slider(
        "Required -10 dB Bandwidth (MHz)",
        min_value=150,
        max_value=900,
        value=450,
        step=10,
    )
    target_depth_db = st.sidebar.slider(
        "Target Return Loss Depth (dB)",
        min_value=-35,
        max_value=-15,
        value=-24,
        step=1,
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "Adjust the desired RF specifications above. **InverseNet** predicts physical "
        "geometry in one forward pass, and **solve_rdra_dwm()** verifies exact physical S11."
    )

    # Inference & exact DWM physics verification
    target_s11 = construct_lorentzian_target(target_f0_ghz, target_bw_mhz, target_depth_db)
    params, surrogate_s11 = synthesize_rdra(target_s11, fwd_net, inv_net, scaler)
    dwm_verified = solve_rdra_dwm(
        W_mm=params["W_mm"],
        L_mm=params["L_mm"],
        H_mm=params["H_mm"],
        er=params["er"],
        slot_ratio=params["slot_ratio"],
    )

    f0_err_mhz = (dwm_verified["f0_ghz"] - target_f0_ghz) * 1000.0

    # KPI Metric Cards
    st.subheader("Synthesized Physical Geometry & Verified Performance")
    row1 = st.columns(4)
    row1[0].metric("Width W", f"{params['W_mm']:.2f} mm")
    row1[1].metric("Length L", f"{params['L_mm']:.2f} mm")
    row1[2].metric("Height H", f"{params['H_mm']:.2f} mm")
    row1[3].metric("Permittivity εᵣ", f"{params['er']:.2f}")

    row2 = st.columns(4)
    row2[0].metric("Slot Ratio (Ls/W)", f"{params['slot_ratio']:.3f}")
    row2[1].metric(
        "Verified f₀ Error",
        f"{f0_err_mhz:+.1f} MHz",
        delta=f"f₀ = {dwm_verified['f0_ghz']:.3f} GHz",
        delta_color="off",
    )
    row2[2].metric(
        "Verified -10 dB BW",
        f"{dwm_verified['bw_mhz']:.1f} MHz",
        delta=f"{dwm_verified['bw_mhz'] - target_bw_mhz:+.1f} MHz vs target",
    )
    row2[3].metric(
        "Radiation Q_rad",
        f"{dwm_verified['q_rad']:.2f}",
        delta=f"β = {dwm_verified['beta']:.3f}",
        delta_color="off",
    )

    # Charts: S11 comparison + 3D wireframe preview
    col_chart, col_3d = st.columns([1.35, 1.0])
    with col_chart:
        fig_s11 = build_s11_comparison_figure(
            FREQ_GRID_GHZ,
            target_s11,
            surrogate_s11,
            dwm_verified["s11_db"],
        )
        st.plotly_chart(fig_s11, width="stretch")

    with col_3d:
        fig_3d = build_3d_dra_wireframe(
            params["W_mm"],
            params["L_mm"],
            params["H_mm"],
            params["er"],
            params["slot_ratio"],
        )
        st.plotly_chart(fig_3d, width="stretch")

    # Export section
    st.subheader("Export Synthesized Design")
    export_payload = {
        "targets": {
            "target_f0_ghz": target_f0_ghz,
            "target_bw_mhz": target_bw_mhz,
            "target_depth_db": target_depth_db,
        },
        "synthesized_geometry": params,
        "dwm_verification": {
            "f0_ghz": dwm_verified["f0_ghz"],
            "f0_error_mhz": round(f0_err_mhz, 3),
            "bw_mhz": dwm_verified["bw_mhz"],
            "q_rad": dwm_verified["q_rad"],
            "beta": dwm_verified["beta"],
            "s11_min_db": dwm_verified["s11_min_db"],
        },
        "frequency_sweep": [
            {
                "freq_ghz": round(float(f), 4),
                "target_s11_db": round(float(t), 4),
                "surrogate_s11_db": round(float(s), 4),
                "dwm_verified_s11_db": round(float(v), 4),
            }
            for f, t, s, v in zip(
                FREQ_GRID_GHZ, target_s11, surrogate_s11, dwm_verified["s11_db"]
            )
        ],
    }

    sweep_df = pd.DataFrame(export_payload["frequency_sweep"])
    for k, v in params.items():
        sweep_df[k] = round(v, 5)
    sweep_df["verified_f0_ghz"] = round(dwm_verified["f0_ghz"], 5)
    sweep_df["verified_bw_mhz"] = round(dwm_verified["bw_mhz"], 3)
    sweep_df["q_rad"] = round(dwm_verified["q_rad"], 4)

    dl_col1, dl_col2, _ = st.columns([1, 1, 3])
    with dl_col1:
        st.download_button(
            label="Download Design JSON",
            data=json.dumps(export_payload, indent=2),
            file_name=f"rdra_design_{target_f0_ghz:.2f}GHz.json",
            mime="application/json",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Download S11 Sweep CSV",
            data=sweep_df.to_csv(index=False),
            file_name=f"rdra_design_{target_f0_ghz:.2f}GHz.csv",
            mime="text/csv",
            width="stretch",
        )


if __name__ == "__main__":
    main()
