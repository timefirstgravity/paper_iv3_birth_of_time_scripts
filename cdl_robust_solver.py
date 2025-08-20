#!/usr/bin/env python3
"""
Clean, robust CDL solver using IVP with events and constraint monitoring
Implements all targeted fixes for numerical stability.

Author: Time-First Gravity Collaboration
Date: 2025-08-20
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, simpson
from scipy.optimize import brentq
import json

# Units: 8πG = 1, M_Pl² = 1
G_8PI = 1.0
MPL2 = 1.0

class CDLSolver:
    """
    Robust CDL solver with targeted numerical improvements:
    1. Events for clean south pole detection
    2. Constraint monitoring
    3. Stable on-shell action computation
    4. Proper near-origin series expansion
    """
    
    def __init__(self, V_func, dV_func, Mpl2=1.0):
        self.V = V_func
        self.dV = dV_func
        self.Mpl2 = Mpl2
        
    def constraint_residual(self, xi, phi, rho, phip, rhop):
        """
        Hamiltonian constraint violation:
        C = ρ'² - [1 + ρ²/(3M_Pl²)(½Φ'² - V)]
        """
        lhs = rhop**2
        rhs = 1.0 + (rho**2 / (3.0 * self.Mpl2)) * (0.5 * phip**2 - self.V(phi))
        return np.abs(lhs - rhs)
        
    def cdl_equations(self, xi, y):
        """
        CDL equations with proper physics and numerical stability:
        y = [Φ, Φ', ρ, ρ']
        
        Φ'' + 3(ρ'/ρ)Φ' = dV/dΦ
        ρ'' = -(1/3M_Pl²)ρ[Φ'² + V(Φ)]
        """
        phi, phip, rho, rhop = y
        
        if xi < 1e-8:
            # Near-origin series expansion
            # Φ(ξ) ≈ Φ₀ + (1/8)V'(Φ₀)ξ² + ...
            # ρ(ξ) ≈ ξ, ρ'(ξ) ≈ 1
            phipp = self.dV(phi) / 4.0
            rhopp = 0.0  # ρ' ~ 1 is enforced by ICs
        else:
            # Away from origin - stable form
            rho_safe = max(abs(rho), 1e-12)
            
            # Φ equation (NO extra 3/ξ term when ρ is dynamical)
            friction = 3.0 * rhop / rho_safe
            phipp = self.dV(phi) - friction * phip
            
            # ρ equation (NEGATIVE sign!)
            rhopp = -(rho_safe / (3.0 * self.Mpl2)) * (phip**2 + self.V(phi))
            
        return [phip, phipp, rhop, rhopp]
    
    def rho_zero_event(self, xi, y):
        """Event: ρ returns to zero (south pole)"""
        return y[2]  # ρ
    rho_zero_event.terminal = True
    rho_zero_event.direction = -1  # Decreasing only
    
    def solve_cdl_bounce(self, phi_center, xi_max=50):
        """
        Solve CDL using robust IVP with events
        """
        # Near-origin initialization with series expansion
        xi0 = 1e-6
        phi0 = phi_center + 0.125 * self.dV(phi_center) * xi0**2
        y0 = [phi0, 0.0, xi0, 1.0]  # [Φ, Φ', ρ, ρ']
        
        try:
            sol = solve_ivp(
                self.cdl_equations,
                (xi0, xi_max),
                y0,
                method='Radau',  # Best for stiff problems
                events=[self.rho_zero_event],
                rtol=1e-8,
                atol=1e-10,
                max_step=1.0,
                dense_output=True
            )
            
            if not sol.success:
                return None
                
            # Extract solution
            xi = sol.t
            phi, phip, rho, rhop = sol.y
            
            # Check if we reached south pole
            reached_south_pole = len(sol.t_events[0]) > 0
            if reached_south_pole:
                # Truncate at south pole
                event_time = sol.t_events[0][0]
                mask = xi <= event_time * 1.001  # Small buffer
                xi = xi[mask]
                phi = phi[mask]
                phip = phip[mask]
                rho = rho[mask] 
                rhop = rhop[mask]
            
            # Check constraint violation
            constraint_err = self.constraint_residual(xi, phi, rho, phip, rhop)
            max_constraint = np.max(constraint_err)
            
            # Compute action
            S_E = self.on_shell_action(xi, phi, rho)
            
            return {
                'xi': xi,
                'phi': phi,
                'rho': rho,
                'phip': phip,
                'rhop': rhop,
                'S_E': S_E,
                'constraint_error': max_constraint,
                'converged': max_constraint < 1e-6,
                'reached_south_pole': reached_south_pole,
                'domain_length': xi[-1]
            }
            
        except Exception as e:
            print(f"CDL solver failed: {e}")
            return None
    
    def on_shell_action(self, xi, phi, rho):
        """
        On-shell Euclidean action (numerically stable):
        S_E = 4π² ∫ dξ (ρ³V(Φ) - 3M_Pl²ρ)
        """
        # Handle potential sign issues with ρ near endpoints
        rho_safe = np.abs(rho)
        integrand = 4 * np.pi**2 * (rho_safe**3 * self.V(phi) - 3.0 * self.Mpl2 * rho_safe)
        
        # Handle origin singularity
        if len(integrand) > 0:
            integrand[0] = 0.0
            
        return simpson(integrand, x=xi)
    
    def false_vacuum_action(self, V_fv):
        """
        Analytic dS false vacuum action for clean subtraction
        ρ(ξ) = (1/H)sin(Hξ), ξ ∈ [0, π/H]
        """
        H = np.sqrt(V_fv / (3.0 * self.Mpl2))
        xi_max = np.pi / H
        
        xi = np.linspace(0, xi_max, 2000)
        rho_fv = (1.0/H) * np.sin(H * xi)
        
        integrand = 4 * np.pi**2 * (rho_fv**3 * V_fv - 3.0 * self.Mpl2 * rho_fv)
        return simpson(integrand, x=xi)
    
    def bounce_exponent(self, solution, V_fv):
        """
        Bounce exponent B = S_E[bounce] - S_E[false vacuum]
        """
        if solution is None or not solution['converged']:
            return np.inf
        
        S_bounce = solution['S_E']
        S_fv = self.false_vacuum_action(V_fv)
        return S_bounce - S_fv
    
    def find_bounce_solution(self, phi_tv, phi_fv, phi_top, max_attempts=30):
        """
        Find bounce solution by trying multiple initial φ values
        """
        phi_guesses = np.linspace(phi_tv + 0.02, phi_top - 0.02, max_attempts)
        
        best_solution = None
        best_constraint = float('inf')
        
        for phi_center in phi_guesses:
            solution = self.solve_cdl_bounce(phi_center)
            
            if solution and solution['converged']:
                if solution['constraint_error'] < best_constraint:
                    best_constraint = solution['constraint_error']
                    best_solution = solution
        
        return best_solution

def solve_cdl_adw(v, lambda_, epsilon, V0=0.0):
    """
    Solve CDL for ADW potential - main API function
    """
    
    # Define potential and derivatives
    def V_adw(phi):
        return V0 + (lambda_/4) * ((phi**2 - v**2)**2) + epsilon * phi
    
    def dV_adw(phi):
        return lambda_ * phi * (phi**2 - v**2) + epsilon
    
    def d2V_adw(phi):
        return lambda_ * (3*phi**2 - v**2)
    
    # Find critical points robustly
    phi_range = np.linspace(-3*v, 3*v, 5000)
    dV_vals = np.array([dV_adw(p) for p in phi_range])
    
    roots = []
    for i in range(len(phi_range)-1):
        if dV_vals[i] * dV_vals[i+1] < 0:
            try:
                root = brentq(dV_adw, phi_range[i], phi_range[i+1])
                roots.append(root)
            except:
                pass
    
    if len(roots) < 3:
        return None
    
    roots = sorted(roots)
    minima = [r for r in roots if d2V_adw(r) > 0]
    maxima = [r for r in roots if d2V_adw(r) < 0]
    
    if len(minima) < 2 or len(maxima) < 1:
        return None
    
    # Identify critical points
    V_minima = [V_adw(r) for r in minima]
    phi_tv = minima[np.argmin(V_minima)]  # True vacuum (global min)
    phi_fv = minima[np.argmax(V_minima)]  # False vacuum (local min)
    phi_top = maxima[0]  # Barrier top
    
    # Check regime
    Delta_V = V_adw(phi_fv) - V_adw(phi_tv)
    if Delta_V <= 0:
        return None
    
    m_top_sq = abs(d2V_adw(phi_top))
    H_fv_sq = (G_8PI/3) * V_adw(phi_fv)
    regime_ratio = m_top_sq / (4 * H_fv_sq) if H_fv_sq > 0 else np.inf
    regime = "CDL" if regime_ratio > 1 else "HM"
    
    # Solve CDL
    solver = CDLSolver(V_adw, dV_adw)
    solution = solver.find_bounce_solution(phi_tv, phi_fv, phi_top)
    
    if solution:
        V_fv = V_adw(phi_fv)
        B = solver.bounce_exponent(solution, V_fv)
        
        return {
            'critical_points': {
                'phi_tv': phi_tv,
                'phi_fv': phi_fv, 
                'phi_top': phi_top
            },
            'regime': {
                'Delta_V': Delta_V,
                'm_top_sq': m_top_sq,
                'H_fv_sq': H_fv_sq,
                'ratio': regime_ratio,
                'type': regime
            },
            'solution': solution,
            'bounce_exponent': B
        }
    
    return None

def test_clean_solver():
    """Test the clean CDL solver"""
    
    print("=" * 60)
    print("Testing Clean CDL Solver")
    print("=" * 60)
    
    # Use working ADW parameters from successful sweep
    v = 2.0
    lambda_ = 0.05
    epsilon = 0.01
    
    print(f"ADW Parameters: v={v}, λ={lambda_}, ε={epsilon}")
    
    result = solve_cdl_adw(v, lambda_, epsilon)
    
    if result:
        crit = result['critical_points']
        regime = result['regime']
        sol = result['solution']
        B = result['bounce_exponent']
        
        print(f"\\n✓ SUCCESS")
        print(f"Critical Points:")
        print(f"  φ_tv = {crit['phi_tv']:.3f}")
        print(f"  φ_fv = {crit['phi_fv']:.3f}")
        print(f"  φ_top = {crit['phi_top']:.3f}")
        
        print(f"\\nRegime Analysis:")
        print(f"  ΔV = {regime['Delta_V']:.3e}")
        print(f"  m²_top/4H²_fv = {regime['ratio']:.2f}")
        print(f"  Type: {regime['type']}")
        
        print(f"\\nBounce Solution:")
        print(f"  Domain length = {sol['domain_length']:.2f}")
        print(f"  Constraint error = {sol['constraint_error']:.2e}")
        print(f"  Reached south pole = {sol['reached_south_pole']}")
        print(f"  Bounce exponent B = {B:.2e}")
        
        # Acceptance checks
        checks = {
            'constraint_ok': sol['constraint_error'] < 1e-6,
            'south_pole_ok': sol['reached_south_pole'],
            'action_finite': np.isfinite(B),
            'regime_consistent': regime['type'] == "CDL" and regime['ratio'] > 1
        }
        
        print(f"\\nAcceptance Checks:")
        for check, passed in checks.items():
            print(f"  {check}: {'✓' if passed else '✗'}")
        
        all_passed = all(checks.values())
        print(f"\\nOverall: {'✓ PASSED' if all_passed else '✗ FAILED'}")
        
        if all_passed:
            # Save results
            output = {
                'parameters': {'v': v, 'lambda': lambda_, 'epsilon': epsilon},
                'critical_points': {k: float(v) for k, v in crit.items()},
                'regime': {k: float(v) if isinstance(v, (int, float)) else v 
                          for k, v in regime.items()},
                'bounce_exponent': float(B),
                'domain_length': float(sol['domain_length']),
                'constraint_error': float(sol['constraint_error']),
                'converged': True
            }
            
            with open('cdl_clean_results.json', 'w') as f:
                json.dump(output, f, indent=2)
                
            print(f"\\nResults saved to cdl_clean_results.json")
        
        return result
    else:
        print(f"\\n✗ FAILED to find solution")
        return None

if __name__ == "__main__":
    result = test_clean_solver()