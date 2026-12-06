# DRA-Synth: AI-Driven Inverse Rectangular DRA Bandwidth Synthesizer

**DRA-Synth** is an electromagnetic inverse-design system for aperture-coupled **Rectangular Dielectric Resonator Antennas (RDRAs)** operating in the fundamental $TE_{111}^y$ mode across **3.0–8.0 GHz**. It pairs an analytical **Dielectric Waveguide Model (DWM)** physics solver with a **PyTorch Tandem Neural Network (TNN)** to resolve the electromagnetic one-to-many non-uniqueness problem and provide real-time physical verification via an interactive Streamlit dashboard.

---

## Project Structure

```text
DRA_SYSTEM/
├── app.py                  # Interactive Streamlit engineering dashboard & 3D preview
├── requirements.txt        # Python dependencies
├── README.md               # Setup, physics formulation, and usage guide
├── data/
│   └── dra_dataset.csv     # 3,000 LHS-sampled valid RDRA designs (generated)
├── models/
│   ├── forward_net.pth     # Trained ForwardNet surrogate weights (generated)
│   ├── inverse_net.pth     # Trained InverseNet synthesizer weights (generated)
│   └── scaler.json         # Min-Max feature bounds & S11 normalization metadata
└── src/
    ├── dwm_physics.py      # Analytical DWM solver & Latin Hypercube dataset generator
    └── train_tnn.py        # PyTorch Tandem Neural Network training pipeline
```

---

## Mathematical Formulation

### 1. Dielectric Waveguide Model ($TE_{111}^y$ Mode)

For a rectangular dielectric block of width $W$, length $L$, height $H$, and relative permittivity $\varepsilon_r$ mounted on an infinite ground plane ($z = 0$):

- Transverse wavenumbers from magnetic-wall and ground-plane image boundary conditions:
  $$k_x = \frac{\pi}{W}, \qquad k_z = \frac{\pi}{2H}$$
- Transcendental characteristic equation along the $y$-axis:
  $$k_y \tan\left(\frac{k_y L}{2}\right) = \sqrt{(\varepsilon_r - 1)k_0^2 - k_y^2}, \qquad k_0^2 = \frac{k_x^2 + k_y^2 + k_z^2}{\varepsilon_r}$$
  Solved numerically via Brent's root-finding method (`scipy.optimize.brentq`) to obtain resonant frequency $f_0 = \frac{c_0 k_0}{2\pi}$.
- Radiation quality factor $Q_{rad}$ from equivalent magnetic dipole radiation into the upper half-space:
  $$Q_{rad} = \frac{3\pi}{128} \frac{\varepsilon_r}{(\varepsilon_r - 1)^2} \frac{W L H \, k_x^2 k_y^2 k_z^2 (k_x^2 + k_z^2)}{k_0^5 \sin^2(k_y L / 2)} \left(1 + \frac{\sin(k_y L)}{k_y L}\right)$$
- Single-port resonator return loss across $f \in [3.0, 8.0]\text{ GHz}$ (101 frequency points) with slot coupling factor $\beta$:
  $$\Gamma(f) = \frac{(1 - \beta) + j Q_{rad}\left(\frac{f}{f_0} - \frac{f_0}{f}\right)}{(1 + \beta) + j Q_{rad}\left(\frac{f}{f_0} - \frac{f_0}{f}\right)}, \qquad S_{11}(f) = 20 \log_{10}|\Gamma(f)|$$

### 2. Tandem Neural Network (TNN) Architecture

Multiple distinct geometries $[W, L, H, \varepsilon_r, \text{slot\_ratio}]$ can yield nearly identical $S_{11}$ curves, causing standard inverse neural networks to average conflicting solutions. DRA-Synth resolves this via a two-stage Tandem Neural Network:

1. **ForwardNet** (`5 -> 128 -> 256 -> 256 -> 101`, ReLU): Trained for 150 epochs (`Adam`, `lr=1e-3`, `MSELoss`) to map Min-Max scaled geometry parameters to normalized $S_{11}/30$ spectra, then frozen.
2. **InverseNet** (`101 -> 256 -> 256 -> 128 -> 5`, ReLU + Sigmoid): Trained for 200 epochs in series with the frozen `ForwardNet` by minimizing $\text{MSE}(\text{ForwardNet}(\text{InverseNet}(S_{11})), S_{11})$.

---

## Setup & Execution

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Physics Dataset (`3,000` LHS Samples)
```powershell
python src/dwm_physics.py
```

### 3. Train Tandem Neural Network
```powershell
python src/train_tnn.py
```

### 4. Launch Interactive Dashboard
```powershell
streamlit run app.py
```
