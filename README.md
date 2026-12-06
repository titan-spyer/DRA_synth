# DRA-Synth: Research-Grade Multi-Mode Inverse RDRA Engineering Studio

**DRA-Synth** is an AI-driven electromagnetic synthesis and verification platform for aperture-coupled **Rectangular Dielectric Resonator Antennas (RDRAs)** across **3.0–8.0 GHz**. It combines a coupled dual-mode ($TE_{111}^y + TE_{113}^y$) **Dielectric Waveguide Model (DWM)** solver, a **PyTorch Tandem Neural Network (TNN)** with constrained commercial ceramic optimization, a **300-run Monte Carlo CNC & air-gap yield analyzer**, far-field radiation pattern modeling, and **Ansys HFSS (`PyAEDT`)** script export.

---

## Key Capabilities

1. **Multi-Mode Physics Engine (`src/dwm_physics.py`)**:
   - Solves both fundamental $TE_{111}^y$ ($k_z = \frac{\pi}{2H}$) and higher-order $TE_{113}^y$ ($k_z = \frac{3\pi}{2H}$) modes via `scipy.optimize.brentq`.
   - Combines coupled modal normalized impedances $Z_{\text{norm}}(f) = Z_{111}(f) + Z_{113}(f)$ to capture realistic mode merging and ultra-wideband ($>20\%$) $-10\text{ dB}$ impedance bandwidths.
   - Models adhesive air-gap detuning via $\varepsilon_{\text{eff}} = \frac{\varepsilon_r (H + g)}{H + \varepsilon_r g}$.
   - Computes $E$-plane ($\phi = 0^\circ$) and $H$-plane ($\phi = 90^\circ$) far-field gain patterns (dBi) and numerically integrated peak directivity/gain.
2. **Tandem Neural Network & Commercial Material Optimizer (`src/train_tnn.py`)**:
   - Trains `ForwardNet` (200 epochs) and `InverseNet` (250 epochs) on 4,000 LHS-sampled multi-mode designs.
   - `synthesize_constrained_geometry()` supports both unconstrained single-pass synthesis and locked commercial ceramic optimization (`Alumina 99.5%`, `Rogers RO3010`, `Rogers TMM13i`, `Barium Titanate Composite`) using 120 steps of Adam optimization through the frozen `ForwardNet`.
3. **3-Tab Streamlit Engineering Studio (`app.py`)**:
   - **Tab 1 — Inverse Synthesis & 3D Geometry:** Single-band/mode-merged or Dual-Band 5G synthesis, KPI cards, non-overlapping Plotly $S_{11}$ comparison, and interactive 3D RDRA + coupling slot wireframe preview.
   - **Tab 2 — Pre-Fabrication Tolerance & Yield:** 300-run Monte Carlo simulation ($\Delta W, \Delta L, \Delta H \sim \mathcal{N}(0, 0.08\text{ mm})$, $g \sim U(0, 0.06\text{ mm})$) with First-Pass Yield (%), Mean Frequency Shift, and Min/Max $S_{11}$ envelope.
   - **Tab 3 — Far-Field Patterns & Ansys HFSS Export:** Interactive $E$-plane and $H$-plane polar gain plots, complete `pyaedt` HFSS script generator, and one-click `.py` / `.json` downloads.

---

## Execution

```powershell
# 1. Regenerate 4,000 multi-mode DWM samples
.venv\Scripts\python.exe src\dwm_physics.py

# 2. Train Tandem Neural Network
.venv\Scripts\python.exe src\train_tnn.py

# 3. Launch Engineering Studio
.venv\Scripts\streamlit.exe run app.py
```
