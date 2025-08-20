# Birth of Time Scripts

This repository contains Python scripts for numerical analysis of cosmological tunneling processes and early universe evolution, specifically for paper IV.3: "Birth of Time". The scripts implement calculations for both Coleman-De Luccia (CDL) tunneling and Hawking-Moss (HM) instantons in various potential landscapes.

## Overview

The project investigates two primary scenarios:

- **ADW (Asymmetric Double Well) Potential**: Supports CDL tunneling from false to true vacuum
- **SBS (Shoulder-Basin-Shoulder) Potential**: Exhibits Hawking-Moss transitions in thick-wall regime

All scripts use natural units where 8πG = 1 and employ the "time-first dictionary" convention: a(τ) = e^(-Φ), H = -dΦ/dτ.

## Scripts Description

### 1. `sbs_potential_solver.py`

**Purpose**: Analyzes Shoulder-Basin-Shoulder potentials for thick-wall/Hawking-Moss regime tunneling.

**Functionality**:

- Implements SBS potential: V(Φ) = V₀ + α(Φ-Φₛ) + A·exp[-(Φ-Φᵦ)²/2σ²] + β(Φ-Φₜ)⁴/4
- Finds critical points (basin minimum, barrier top, shoulder region)
- Attempts thick-wall bounce solutions
- Computes Hawking-Moss action: B_HM = 24π²/H⁴
- Regime discrimination using barrier-top criterion

**Outputs**:

- `fig_sbs_analysis.png`: 6-panel analysis plot
- `sbs_results.json`: Critical points, regime analysis, and actions

**Key Adjustable Parameters** (lines 209-218):

```python
Phi_t = 0.0      # Basin center
Phi_b = 2.5      # Bump center  
Phi_s = 0.0      # Shoulder reference point
sigma = 0.5      # Bump width
A = 2e-3         # Bump height
alpha = 1.5e-4   # Shoulder slope
beta = 1e-3      # Basin curvature
V0 = 0.0         # Potential offset
```

### 2. `frw_handoff.py`

**Purpose**: Evolves FRW universe from bounce initial data using time-first dictionary.

**Functionality**:

- Implements FRW evolution: d²Φ/dτ² = 3(dΦ/dτ)² - dV/dΦ
- Extracts physical quantities: a = e^(-Φ), H = -dΦ/dτ
- Computes energy density, pressure, and equation of state
- Analyzes both ADW and SBS potentials
- Validates Friedmann constraint

**Outputs**:

- `fig_frw_handoff_comparison.png`: Scale factor, Hubble, Φ, and w evolution
- `fig_frw_phase_portraits.png`: Phase space trajectories
- `frw_handoff_results.json`: Evolution summary

**Key Adjustable Parameters**:

- ADW parameters (lines 144-146): `v=6.0`, `lambda_=0.02`, `epsilon=2e-4`
- SBS parameters (lines 177-183): Various potential coefficients
- Initial conditions (lines 155, 198): `Phi_in_adw=2.5`, `Phi_in_sbs=1.5`
- Evolution time: `tau_max=50` (lines 158, 201)

### 3. `cdl_robust_solver.py`

**Purpose**: Robust CDL bounce solver with improved numerical stability.

**Functionality**:

- Solves CDL equations: Φ'' + 3(ρ'/ρ)Φ' = dV/dΦ, ρ'' = -(ρ/3M²)(Φ'² + V)
- Event detection for south pole crossing
- Constraint monitoring for solution validation
- On-shell action computation with false vacuum subtraction
- Handles near-origin series expansions

**Outputs**:

- `cdl_clean_results.json`: Solution data and validation metrics

**Key Adjustable Parameters** (lines 291-293):

```python
v = 2.0          # ADW parameter
lambda_ = 0.05   # Coupling strength
epsilon = 0.01   # Asymmetry parameter
```

**Numerical Parameters**:

- Integration tolerances: `rtol=1e-8`, `atol=1e-10` (lines 94-95)
- Maximum domain: `xi_max=50` (line 78)
- Series expansion threshold: `xi < 1e-8` (line 53)

### 4. `frw_kinematic_weff.py`

**Purpose**: Computes kinematic effective equation of state for FRW evolution.

**Functionality**:

- Models simplified FRW evolution for ADW and SBS cases
- Computes kinematic w_eff = -1 - (2/3)Ḣ/H²
- No field dynamics, just phenomenological models

**Outputs**:

- `frw_evolution_data.npz`: Time series data for both cases
- `frw_evolution_check.png`: Verification plots

**Key Adjustable Parameters**:

- ADW: `Phi_in=2.5`, `t_max=10` (line 11)
- SBS: `Phi_in=1.5`, `t_max=10` (line 51)
- Damping parameters in equations (lines 20, 60)

### 5. `generate_paper_figures.py`

**Purpose**: Creates publication-ready figures for the paper.

**Functionality**:

- Loads data from all previous calculations
- Generates bounce profile comparisons
- Creates FRW evolution plots
- Produces phase portraits
- Generates LaTeX code snippets

**Outputs**:

- `fig_bounce_profiles.png`: CDL vs HM bounce profiles
- `fig_frw_handoff_comparison.png`: FRW evolution comparison
- `fig_frw_phase_portraits.png`: Phase space plots
- `latex_figures.tex`: LaTeX figure code

**Key Adjustable Parameters**:

- Figure DPI: `dpi=300` (lines 88, 152, 193)
- Plot styling parameters (lines 12-18)

### 6. `adw_working_sweep.py`

**Purpose**: Parameter sweep to find working ADW configurations.

**Functionality**:

- Tests multiple ADW parameter combinations
- Finds critical points and classifies regimes (CDL vs HM)
- Computes thin-wall estimates
- Attempts numerical bounce solutions
- Creates regime discrimination plots

**Outputs**:

- `adw_working_results.json`: All tested configurations
- `fig_adw_working_regimes.png`: CDL/HM regime map

**Key Adjustable Parameters** (lines 200-202):

```python
v_vals = [1.5, 2.0, 3.0]                    # Field VEV values
lambda_vals = [0.01, 0.05, 0.1, 0.2]       # Coupling strengths  
epsilon_vals = [0.001, 0.005, 0.01, 0.02, 0.05]  # Asymmetry parameters
```

### 7. `ADW bounce profile.py`

**Purpose**: Simple visualization script for ADW bounce profiles.

**Functionality**:

- Loads and plots saved bounce profile data
- Creates potential landscape visualization
- Marks critical points (true vacuum, false vacuum, barrier top)

**Outputs**:

- `fig_adw_bounce_profile.png`: Bounce profile plot
- `fig_adw_potential.png`: Potential landscape

**Key Adjustable Parameters** (line 20):

```python
v, lam, eps, V0 = 2.0, 0.05, 0.01, 0.0  # ADW parameters
```

### 8. `final_paper_data.py`

**Purpose**: Unified script to generate all final data with consistent conventions.

**Functionality**:

- Implements unified ADW potential: V = (λ/4)(φ² - v²)² + εφ
- Generates CDL bounce solutions
- Computes Hawking-Moss actions
- Evolves FRW with kinematic equation of state
- Creates complete dataset for paper

**Outputs**:

- `adw_bounce_profile.npz`: CDL solution data
- `sbs_hm_profile.npz`: Hawking-Moss profile
- `frw_evolution_data.npz`: FRW evolution data
- `final_results_summary.json`: Complete results summary

**Key Adjustable Parameters**:

ADW Potential (lines 25-27):

```python
v: float = 2.0      # Field VEV
lam: float = 0.2    # Coupling (λ in V = (λ/4)(φ² - v²)²)  
eps: float = 0.01   # Asymmetry parameter
```

FRW Evolution (lines 205, 346, 353):

```python
damping = 2.0       # ADW damping parameter
damping = 0.3       # SBS damping parameter  
t_max = 10          # Evolution time
```

## Usage Instructions

### Basic Analysis

1. Run individual scripts to explore specific aspects:

   ```bash
   python sbs_potential_solver.py    # SBS/HM analysis
   python cdl_robust_solver.py       # CDL bounce solving
   python frw_handoff.py             # FRW evolution
   ```

2. For complete data generation:

   ```bash
   python final_paper_data.py        # Generates all datasets
   python generate_paper_figures.py  # Creates publication figures
   ```

### Parameter Exploration

- Modify parameters in individual scripts to explore different regimes
- Use `adw_working_sweep.py` to systematically explore parameter space
- Adjust numerical tolerances for higher precision (at computational cost)

## Dependencies

- numpy: Numerical computations
- scipy: Integration, optimization, root finding
- matplotlib: Plotting and visualization
- json: Data serialization
- dataclasses: Structured data containers

## Physical Conventions

- **Units**: Natural units with 8πG = 1, M_Pl² = 1
- **Time-first dictionary**: a(τ) = e^(-Φ), H = -dΦ/dτ
- **Action**: Euclidean action with false vacuum subtraction
- **Regime classification**: CDL if m²_top > 4H²_fv, otherwise HM

## File Dependencies

Some scripts expect data files from others:

- `generate_paper_figures.py` requires `.npz` files from other scripts
- `ADW bounce profile.py` expects `adw_bounce_profile.npz`
- Run `final_paper_data.py` first to ensure all data files exist

## Numerical Considerations

- Scripts use adaptive integration with event detection
- Constraint monitoring validates solution quality
- Near-origin series expansions handle coordinate singularities
- Multiple shooting attempts improve convergence rates

---

**Date**: 2025-08-20  
**Purpose**: Numerical analysis for paper IV.3: Birth of Time

