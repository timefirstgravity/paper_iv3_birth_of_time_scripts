#!/usr/bin/env python3
"""
Shoulder + Basin (SBS) potential solver
Explores thick-wall/Hawking-Moss regime for the birth of time.

Author: Time-First Gravity Collaboration
Date: 2025-08-20
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint, simpson
from scipy.optimize import minimize_scalar, minimize
from dataclasses import dataclass
from typing import Tuple, Optional
import json

# Units: 8πG = 1, κ = 1
G_8PI = 1.0
KAPPA = 1.0

@dataclass
class SBSParams:
    """Parameters for Shoulder + Basin potential"""
    Phi_t: float  # Basin center
    Phi_b: float  # Bump center
    Phi_s: float  # Shoulder reference point
    sigma: float  # Bump width
    A: float  # Bump height
    alpha: float  # Shoulder slope
    beta: float  # Basin curvature
    V0: float = 0.0
    
    def __repr__(self):
        return (f"SBS(Φ_t={self.Phi_t}, Φ_b={self.Phi_b}, "
                f"σ={self.sigma}, A={self.A:.2e}, α={self.alpha:.2e}, β={self.beta:.2e})")

class SBSPotential:
    """Shoulder + Basin potential: high-Φ shoulder → barrier → finite-Φ basin"""
    
    def __init__(self, params: SBSParams):
        self.p = params
        
    def V(self, phi: float) -> float:
        """V(Φ) = V₀ + α(Φ-Φₛ) + A·exp[-(Φ-Φᵦ)²/2σ²] + β(Φ-Φₜ)⁴/4"""
        p = self.p
        linear = p.alpha * (phi - p.Phi_s)
        gaussian = p.A * np.exp(-0.5 * ((phi - p.Phi_b)**2) / (p.sigma**2))
        quartic = (p.beta/4) * (phi - p.Phi_t)**4
        return p.V0 + linear + gaussian + quartic
    
    def dV_dphi(self, phi: float) -> float:
        """First derivative dV/dΦ"""
        p = self.p
        dlinear = p.alpha
        dgaussian = -p.A * (phi - p.Phi_b) / (p.sigma**2) * np.exp(-0.5 * ((phi - p.Phi_b)**2) / (p.sigma**2))
        dquartic = p.beta * (phi - p.Phi_t)**3
        return dlinear + dgaussian + dquartic
    
    def d2V_dphi2(self, phi: float) -> float:
        """Second derivative d²V/dΦ²"""
        p = self.p
        exp_term = np.exp(-0.5 * ((phi - p.Phi_b)**2) / (p.sigma**2))
        d2gaussian = p.A * exp_term * (((phi - p.Phi_b)**2 / (p.sigma**4)) - (1 / p.sigma**2))
        d2quartic = 3 * p.beta * (phi - p.Phi_t)**2
        return d2gaussian + d2quartic
    
    def find_critical_points(self) -> dict:
        """Find basin minimum, barrier top, and shoulder region"""
        
        # Basin minimum (near Phi_t)
        result = minimize_scalar(self.V, bounds=(self.p.Phi_t - 2, self.p.Phi_t + 2), 
                                method='bounded')
        phi_basin = result.x
        
        # Barrier top (near Phi_b)
        result = minimize_scalar(lambda x: -self.V(x), 
                                bounds=(phi_basin, self.p.Phi_b + 3*self.p.sigma),
                                method='bounded')
        phi_top = result.x
        
        # Shoulder region: find point where |dV/dΦ| is minimized
        # Search in window [phi_b + 2σ, phi_b + 6σ]
        phi_s_min = self.p.Phi_b + 2*self.p.sigma
        phi_s_max = self.p.Phi_b + 6*self.p.sigma
        result = minimize_scalar(lambda x: abs(self.dV_dphi(x)), 
                                bounds=(phi_s_min, phi_s_max),
                                method='bounded')
        phi_shoulder = result.x
        
        return {
            'phi_basin': phi_basin,
            'phi_top': phi_top,
            'phi_shoulder': phi_shoulder,
            'V_basin': self.V(phi_basin),
            'V_top': self.V(phi_top),
            'V_shoulder': self.V(phi_shoulder)
        }
    
    def hawking_moss_action(self, phi_top: float, phi_shoulder: float) -> float:
        """Hawking-Moss instanton action"""
        V_top = self.V(phi_top)
        V_shoulder = self.V(phi_shoulder)
        
        # B_HM = 24π²/H⁴ where H² = (8πG/3)V
        if V_shoulder > 0:
            H_sq = (G_8PI/3) * V_shoulder
            B_HM = 24 * np.pi**2 / (H_sq**2)
            # Include barrier correction
            Delta_V = V_top - V_shoulder
            if Delta_V > 0:
                B_HM *= (1 + Delta_V/V_shoulder)**2
        else:
            B_HM = np.inf
            
        return B_HM

class SBSBounceSolver:
    """Numerical solver for SBS bounce (thick-wall/HM regime)"""
    
    def __init__(self, potential: SBSPotential):
        self.pot = potential
        
    def bounce_eom(self, y, xi):
        """Bounce equation of motion (flat space)"""
        phi, dphi = y
        
        if xi < 1e-10:
            # Near origin
            d2phi = self.pot.dV_dphi(phi) / 4
        else:
            d2phi = self.pot.dV_dphi(phi) - (3/xi) * dphi
            
        return [dphi, d2phi]
    
    def shoot_from_top(self, phi_top: float, epsilon: float = 0.01, 
                      xi_max: float = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        For thick-wall/HM, start near barrier top with small velocity
        This mimics the Hawking-Moss saddle point approach
        """
        xi = np.linspace(0, xi_max, 5000)
        
        # Start slightly below top with small inward velocity
        phi_0 = phi_top - epsilon
        dphi_0 = -epsilon/10  # Small negative velocity
        
        y0 = [phi_0, dphi_0]
        
        try:
            sol = odeint(self.bounce_eom, y0, xi)
            return xi, sol[:, 0]
        except:
            return xi, None
    
    def find_thick_wall_bounce(self, crit_points: dict) -> Optional[dict]:
        """Find thick-wall bounce for SBS potential"""
        
        phi_basin = crit_points['phi_basin']
        phi_top = crit_points['phi_top']
        phi_shoulder = crit_points['phi_shoulder']
        
        best_result = None
        min_error = float('inf')
        
        # Try different starting points near barrier
        for epsilon in np.logspace(-3, -1, 10):
            xi, phi = self.shoot_from_top(phi_top, epsilon)
            
            if phi is None:
                continue
                
            # Check if solution interpolates between shoulder and basin
            if phi[-1] > phi_shoulder - 1:
                # Reached shoulder region
                error = abs(phi[0] - phi_basin)
                
                if error < min_error:
                    min_error = error
                    best_result = {
                        'xi': xi,
                        'phi': phi,
                        'epsilon': epsilon,
                        'converged': error < 1.0
                    }
        
        return best_result
    
    def compute_action(self, xi: np.ndarray, phi: np.ndarray, 
                       V_ref: float = None) -> float:
        """Compute Euclidean action"""
        dphi = np.gradient(phi, xi)
        
        if V_ref is None:
            V_ref = self.pot.V(phi[-1])  # Use endpoint as reference
            
        integrand = 2 * np.pi**2 * xi**3 * (
            0.5 * dphi**2 + self.pot.V(phi) - V_ref
        )
        
        integrand[0] = 0  # Handle origin
        
        return simpson(integrand, x=xi)

def analyze_sbs_potential():
    """Analyze SBS potential in thick-wall/HM regime"""
    
    # SBS seed parameters (thick-wall/HM friendly)
    params = SBSParams(
        Phi_t=0.0,      # Basin at Φ=0
        Phi_b=2.5,      # Bump at Φ=2.5
        Phi_s=0.0,      # Shoulder reference
        sigma=0.5,      # Bump width
        A=2e-3,         # Bump height
        alpha=1.5e-4,   # Shoulder slope
        beta=1e-3,      # Basin curvature
        V0=0.0
    )
    
    pot = SBSPotential(params)
    solver = SBSBounceSolver(pot)
    
    print("=" * 60)
    print("SBS (Shoulder + Basin) Potential Analysis")
    print("=" * 60)
    print(f"\nParameters: {params}")
    
    # Find critical points
    crit = pot.find_critical_points()
    
    print(f"\nCritical Points:")
    print(f"  Φ_basin = {crit['phi_basin']:.3f}, V = {crit['V_basin']:.2e}")
    print(f"  Φ_top = {crit['phi_top']:.3f}, V = {crit['V_top']:.2e}")
    print(f"  Φ_shoulder = {crit['phi_shoulder']:.3f}, V = {crit['V_shoulder']:.2e}")
    
    # CDL vs HM discriminator using barrier-top criterion
    # For SBS, use barrier top as reference since no true false vacuum
    m_top_sq = abs(pot.d2V_dphi2(crit['phi_top']))
    # Use barrier top for H reference (more physical for SBS)
    H_ref_sq = (G_8PI/3) * crit['V_top']
    ratio = m_top_sq / (4 * H_ref_sq) if H_ref_sq > 0 else np.inf
    
    # Alternative: use shoulder where slope is minimal
    H_shoulder_sq = (G_8PI/3) * crit['V_shoulder']
    
    print(f"\nRegime Discriminator:")
    print(f"  m²_top = {m_top_sq:.2e}")
    print(f"  4H²_ref (at barrier) = {4*H_ref_sq:.2e}")
    print(f"  4H²_shoulder = {4*H_shoulder_sq:.2e}")
    print(f"  Ratio (barrier) = {ratio:.2f}")
    print(f"  Regime: {'CDL' if ratio > 1 else 'HM'}")
    
    # Hawking-Moss action
    B_HM = pot.hawking_moss_action(crit['phi_top'], crit['phi_shoulder'])
    print(f"\nHawking-Moss Action: B_HM = {B_HM:.2e}")
    
    # Try to find thick-wall bounce
    print("\nSearching for thick-wall bounce...")
    result = solver.find_thick_wall_bounce(crit)
    
    if result and result['converged']:
        xi = result['xi']
        phi = result['phi']
        
        # Compute action
        B_thick = solver.compute_action(xi, phi, crit['V_shoulder'])
        
        print(f"\nThick-wall Solution Found:")
        print(f"  Starting ε = {result['epsilon']:.3e}")
        print(f"  B_thick = {B_thick:.2e}")
        print(f"  B_HM/B_thick = {B_HM/B_thick:.2f}")
        
        # Create comprehensive plot
        fig = plt.figure(figsize=(14, 10))
        
        # 1. Potential landscape
        ax1 = plt.subplot(2, 3, 1)
        phi_range = np.linspace(-2, 8, 1000)
        V_vals = [pot.V(p) for p in phi_range]
        ax1.plot(phi_range, V_vals, 'b-', linewidth=2)
        ax1.axvline(crit['phi_basin'], color='g', linestyle='--', label='Basin')
        ax1.axvline(crit['phi_top'], color='r', linestyle='--', label='Barrier')
        ax1.axvline(crit['phi_shoulder'], color='orange', linestyle='--', label='Shoulder')
        ax1.set_xlabel('Φ')
        ax1.set_ylabel('V(Φ)')
        ax1.set_title('SBS Potential')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Bounce profile
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(xi, phi, 'b-', linewidth=2)
        ax2.axhline(crit['phi_basin'], color='g', linestyle='--', alpha=0.5)
        ax2.axhline(crit['phi_top'], color='r', linestyle='--', alpha=0.5)
        ax2.set_xlabel('ξ')
        ax2.set_ylabel('Φ(ξ)')
        ax2.set_title('Thick-wall Bounce Profile')
        ax2.grid(True, alpha=0.3)
        
        # 3. Phase portrait
        ax3 = plt.subplot(2, 3, 3)
        dphi = np.gradient(phi, xi)
        ax3.plot(phi, dphi, 'r-', linewidth=2)
        ax3.set_xlabel('Φ')
        ax3.set_ylabel('dΦ/dξ')
        ax3.set_title('Phase Portrait')
        ax3.grid(True, alpha=0.3)
        
        # 4. Energy density
        ax4 = plt.subplot(2, 3, 4)
        energy = 0.5 * dphi**2 + pot.V(phi)
        ax4.plot(xi, energy, 'g-', linewidth=2)
        ax4.set_xlabel('ξ')
        ax4.set_ylabel('Energy')
        ax4.set_title('Energy Density')
        ax4.grid(True, alpha=0.3)
        
        # 5. Potential derivatives
        ax5 = plt.subplot(2, 3, 5)
        phi_fine = np.linspace(crit['phi_basin']-1, crit['phi_shoulder'], 500)
        dV_vals = [pot.dV_dphi(p) for p in phi_fine]
        d2V_vals = [pot.d2V_dphi2(p) for p in phi_fine]
        ax5.plot(phi_fine, dV_vals, 'b-', label="V'", linewidth=2)
        ax5.plot(phi_fine, d2V_vals, 'r-', label="V''", linewidth=2)
        ax5.axhline(0, color='k', linestyle='-', alpha=0.3)
        ax5.set_xlabel('Φ')
        ax5.set_ylabel('Derivatives')
        ax5.set_title('Potential Derivatives')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Action integrand
        ax6 = plt.subplot(2, 3, 6)
        integrand = xi**3 * (0.5 * dphi**2 + pot.V(phi) - crit['V_shoulder'])
        ax6.plot(xi, integrand, 'purple', linewidth=2)
        ax6.set_xlabel('ξ')
        ax6.set_ylabel('ξ³ × Lagrangian')
        ax6.set_title('Action Integrand')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('fig_sbs_analysis.png', dpi=150)
        plt.show()
        
        # Save results
        output = {
            'params': params.__dict__,
            'critical_points': crit,
            'regime': {
                'm_top_sq': m_top_sq,
                'H_shoulder_sq': H_shoulder_sq,
                'ratio': ratio,
                'type': 'HM' if ratio < 1 else 'CDL'
            },
            'actions': {
                'B_HM': B_HM,
                'B_thick': B_thick,
                'ratio': B_HM/B_thick
            }
        }
        
        with open('sbs_results.json', 'w') as f:
            json.dump(output, f, indent=2)
            
        print(f"\nResults saved to sbs_results.json")
        print(f"Figure saved to fig_sbs_analysis.png")
        
        return result
    else:
        print("Failed to find converged thick-wall solution")
        
        # Still plot the potential
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        phi_range = np.linspace(-2, 8, 1000)
        V_vals = [pot.V(p) for p in phi_range]
        ax.plot(phi_range, V_vals, 'b-', linewidth=2)
        ax.axvline(crit['phi_basin'], color='g', linestyle='--', label='Basin')
        ax.axvline(crit['phi_top'], color='r', linestyle='--', label='Barrier')
        ax.axvline(crit['phi_shoulder'], color='orange', linestyle='--', label='Shoulder')
        ax.set_xlabel('Φ')
        ax.set_ylabel('V(Φ)')
        ax.set_title('SBS Potential (No bounce found)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.savefig('fig_sbs_potential_only.png', dpi=150)
        plt.show()
        
        return None

if __name__ == "__main__":
    result = analyze_sbs_potential()
    print("\n" + "=" * 60)
    print("Analysis complete!")