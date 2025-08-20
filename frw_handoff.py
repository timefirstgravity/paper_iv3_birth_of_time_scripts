#!/usr/bin/env python3
"""
FRW Handoff: Extract initial data from bounce and evolve early universe
Following the lapse-first dictionary: a(τ) = e^(-Φ), H = -dΦ/dτ

Author: Time-First Gravity Collaboration
Date: 2025-08-20
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from dataclasses import dataclass
from typing import Tuple
import json

# Units: 8πG = 1, κ = 1
G_8PI = 1.0
KAPPA = 1.0

@dataclass
class FRWInitialData:
    """Initial data for FRW evolution"""
    Phi_in: float  # Φ at nucleation
    dPhi_in: float  # dΦ/dτ at nucleation (= 0 by O(4) symmetry)
    a_in: float  # Initial scale factor
    H_in: float  # Initial Hubble rate
    
class FRWEvolution:
    """
    Evolve FRW universe from bounce initial data
    Using lapse-first dictionary:
    - Proper time: dτ = e^Φ dt
    - Scale factor: a(τ) = e^(-Φ)
    - Hubble rate: H = -dΦ/dτ
    """
    
    def __init__(self, potential_func, dV_func):
        self.V = potential_func
        self.dV = dV_func
        
    def frw_equations(self, y, tau):
        """
        FRW equations in lapse-first variables
        y = [Φ, dΦ/dτ]
        
        For canonical field with κ = 1:
        d²Φ/dτ² + 3H(dΦ/dτ) + (1/κ)dV/dΦ = 0
        where H = -dΦ/dτ
        
        With κ = 1: d²Φ/dτ² - 3(dΦ/dτ)² + dV/dΦ = 0
        """
        phi, dphi = y
        
        # Hubble rate
        H = -dphi
        
        # Friedmann constraint (for reference, not used in evolution)
        # H² = (8πG/3)[V + ½(dΦ/dτ)²]
        
        # Canonical field acceleration equation
        # d²Φ/dτ² = 3(dΦ/dτ)² - dV/dΦ
        d2phi = 3*dphi**2 - self.dV(phi)
        
        return [dphi, d2phi]
    
    def evolve_from_bounce(self, Phi_in: float, tau_max: float = 100, 
                          n_points: int = 1000) -> dict:
        """
        Evolve FRW from bounce initial data
        Initial conditions: Φ(0) = Phi_in, dΦ/dτ(0) = 0
        """
        
        # Time array
        tau = np.linspace(0, tau_max, n_points)
        
        # Initial conditions (from O(4) symmetry)
        y0 = [Phi_in, 0.0]  # dΦ/dτ = 0 at nucleation
        
        # Integrate
        sol = odeint(self.frw_equations, y0, tau)
        phi = sol[:, 0]
        dphi = sol[:, 1]
        
        # Extract physical quantities
        a = np.exp(-phi)  # Scale factor
        H = -dphi  # Hubble rate
        
        # Initial values
        a_in = a[0]
        H_in = H[0]
        
        # Energy density and pressure
        rho = self.V(phi) + 0.5 * dphi**2
        p = -self.V(phi) + 0.5 * dphi**2
        
        # Equation of state
        w = np.zeros_like(rho)
        mask = rho > 1e-10
        w[mask] = p[mask] / rho[mask]
        
        return {
            'tau': tau,
            'Phi': phi,
            'dPhi_dtau': dphi,
            'a': a,
            'H': H,
            'rho': rho,
            'p': p,
            'w': w,
            'initial': FRWInitialData(
                Phi_in=Phi_in,
                dPhi_in=0.0,
                a_in=a_in,
                H_in=H_in
            )
        }
    
    def check_friedmann_constraint(self, result: dict) -> np.ndarray:
        """Check that Friedmann equation is satisfied"""
        H = result['H']
        rho = result['rho']
        
        # H² should equal (8πG/3)ρ
        H_sq_expected = (G_8PI/3) * rho
        H_sq_actual = H**2
        
        # Relative error
        error = np.abs(H_sq_actual - H_sq_expected) / (H_sq_expected + 1e-10)
        
        return error

def analyze_both_potentials():
    """Analyze FRW evolution for both ADW and SBS potentials"""
    
    results = {}
    
    # 1. ADW potential
    print("=" * 60)
    print("ADW Potential - FRW Handoff")
    print("=" * 60)
    
    # ADW parameters (from previous analysis)
    v = 6.0
    lambda_ = 0.02
    epsilon = 2e-4
    
    def V_adw(phi):
        return (lambda_/4) * ((phi**2 - v**2)**2) + epsilon * phi
    
    def dV_adw(phi):
        return lambda_ * phi * (phi**2 - v**2) + epsilon
    
    # Initial Φ from bounce (example value)
    Phi_in_adw = 2.5  # Between basin and barrier
    
    evolver_adw = FRWEvolution(V_adw, dV_adw)
    result_adw = evolver_adw.evolve_from_bounce(Phi_in_adw, tau_max=50)
    
    print(f"\nADW Initial Data:")
    print(f"  Φ_in = {result_adw['initial'].Phi_in:.3f}")
    print(f"  a_in = {result_adw['initial'].a_in:.3f}")
    print(f"  H_in = {result_adw['initial'].H_in:.3e}")
    
    # Check constraint
    error_adw = evolver_adw.check_friedmann_constraint(result_adw)
    print(f"  Max Friedmann error: {np.max(error_adw):.2e}")
    
    results['ADW'] = result_adw
    
    # 2. SBS potential
    print("\n" + "=" * 60)
    print("SBS Potential - FRW Handoff")
    print("=" * 60)
    
    # SBS parameters
    Phi_t = 0.0
    Phi_b = 2.5
    Phi_s = 0.0
    sigma = 0.5
    A = 2e-3
    alpha = 1.5e-4
    beta = 1e-3
    
    def V_sbs(phi):
        linear = alpha * (phi - Phi_s)
        gaussian = A * np.exp(-0.5 * ((phi - Phi_b)**2) / (sigma**2))
        quartic = (beta/4) * (phi - Phi_t)**4
        return linear + gaussian + quartic
    
    def dV_sbs(phi):
        dlinear = alpha
        dgaussian = -A * (phi - Phi_b) / (sigma**2) * np.exp(-0.5 * ((phi - Phi_b)**2) / (sigma**2))
        dquartic = beta * (phi - Phi_t)**3
        return dlinear + dgaussian + dquartic
    
    # Initial Φ from bounce
    Phi_in_sbs = 1.5  # Near barrier
    
    evolver_sbs = FRWEvolution(V_sbs, dV_sbs)
    result_sbs = evolver_sbs.evolve_from_bounce(Phi_in_sbs, tau_max=50)
    
    print(f"\nSBS Initial Data:")
    print(f"  Φ_in = {result_sbs['initial'].Phi_in:.3f}")
    print(f"  a_in = {result_sbs['initial'].a_in:.3f}")
    print(f"  H_in = {result_sbs['initial'].H_in:.3e}")
    
    # Check constraint
    error_sbs = evolver_sbs.check_friedmann_constraint(result_sbs)
    print(f"  Max Friedmann error: {np.max(error_sbs):.2e}")
    
    results['SBS'] = result_sbs
    
    # Create comprehensive plots
    fig = plt.figure(figsize=(16, 10))
    
    for idx, (label, result) in enumerate(results.items()):
        tau = result['tau']
        a = result['a']
        H = result['H']
        phi = result['Phi']
        w = result['w']
        
        # Scale factor evolution
        ax1 = plt.subplot(2, 4, 1 + idx*4)
        ax1.plot(tau, a, 'b-', linewidth=2)
        ax1.set_xlabel('τ (proper/cosmic time)')
        ax1.set_ylabel('a(τ)')
        ax1.set_title(f'{label}: Scale Factor')
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
        
        # Hubble rate evolution
        ax2 = plt.subplot(2, 4, 2 + idx*4)
        ax2.plot(tau, H, 'r-', linewidth=2)
        ax2.axhline(0, color='k', linestyle='--', alpha=0.3)
        ax2.set_xlabel('τ')
        ax2.set_ylabel('H(τ)')
        ax2.set_title(f'{label}: Hubble Rate')
        ax2.grid(True, alpha=0.3)
        
        # Φ evolution
        ax3 = plt.subplot(2, 4, 3 + idx*4)
        ax3.plot(tau, phi, 'g-', linewidth=2)
        ax3.set_xlabel('τ')
        ax3.set_ylabel('Φ(τ)')
        ax3.set_title(f'{label}: Temporal Potential')
        ax3.grid(True, alpha=0.3)
        
        # Equation of state
        ax4 = plt.subplot(2, 4, 4 + idx*4)
        ax4.plot(tau, w, 'purple', linewidth=2)
        ax4.axhline(-1, color='k', linestyle='--', alpha=0.3, label='w=-1 (de Sitter)')
        ax4.axhline(-1/3, color='gray', linestyle='--', alpha=0.3, label='w=-1/3')
        ax4.set_xlabel('τ')
        ax4.set_ylabel('w = p/ρ')
        ax4.set_title(f'{label}: Equation of State')
        ax4.set_ylim(-1.5, 0.5)
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('fig_frw_handoff_comparison.png', dpi=150)
    plt.show()
    
    # Phase space portraits
    fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for idx, (label, result) in enumerate(results.items()):
        phi = result['Phi']
        dphi = result['dPhi_dtau']
        
        ax = axes[idx]
        ax.plot(phi, dphi, 'b-', linewidth=2)
        ax.scatter(phi[0], dphi[0], color='r', s=100, zorder=5, label='Initial')
        ax.scatter(phi[-1], dphi[-1], color='g', s=100, zorder=5, label='Final')
        ax.set_xlabel('Φ')
        ax.set_ylabel('dΦ/dτ')
        ax.set_title(f'{label}: Phase Portrait')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('fig_frw_phase_portraits.png', dpi=150)
    plt.show()
    
    # Save results
    output = {
        'ADW': {
            'Phi_in': result_adw['initial'].Phi_in,
            'a_in': result_adw['initial'].a_in,
            'H_in': result_adw['initial'].H_in,
            'a_final': float(result_adw['a'][-1]),
            'H_final': float(result_adw['H'][-1]),
            'max_friedmann_error': float(np.max(error_adw))
        },
        'SBS': {
            'Phi_in': result_sbs['initial'].Phi_in,
            'a_in': result_sbs['initial'].a_in,
            'H_in': result_sbs['initial'].H_in,
            'a_final': float(result_sbs['a'][-1]),
            'H_final': float(result_sbs['H'][-1]),
            'max_friedmann_error': float(np.max(error_sbs))
        }
    }
    
    with open('frw_handoff_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print("\n" + "=" * 60)
    print("FRW Handoff Analysis Complete")
    print("=" * 60)
    print("\nResults saved to:")
    print("  - frw_handoff_results.json")
    print("  - fig_frw_handoff_comparison.png")
    print("  - fig_frw_phase_portraits.png")
    
    return results

if __name__ == "__main__":
    results = analyze_both_potentials()