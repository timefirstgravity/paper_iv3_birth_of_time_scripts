#!/usr/bin/env python3
"""
Working ADW parameter sweep with proper parameter ranges
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import odeint, simpson
import json

# Units: 8πG = 1
G_8PI = 1.0

def adw_potential_and_derivatives(v, lambda_, epsilon, V0=0.0):
    """Return ADW potential and its derivatives"""
    
    def V(phi):
        return V0 + (lambda_/4) * ((phi**2 - v**2)**2) + epsilon * phi
    
    def dV(phi):
        return lambda_ * phi * (phi**2 - v**2) + epsilon
    
    def d2V(phi):
        return lambda_ * (3*phi**2 - v**2)
    
    return V, dV, d2V

def find_adw_critical_points(v, lambda_, epsilon):
    """Find critical points of ADW potential"""
    V, dV, d2V = adw_potential_and_derivatives(v, lambda_, epsilon)
    
    # Search for roots in reasonable ranges
    phi_range = np.linspace(-3*v, 3*v, 3000)
    dV_vals = np.array([dV(p) for p in phi_range])
    
    # Find sign changes
    roots = []
    for i in range(len(phi_range)-1):
        if dV_vals[i] * dV_vals[i+1] < 0:
            try:
                root = brentq(dV, phi_range[i], phi_range[i+1])
                roots.append(root)
            except:
                pass
    
    if len(roots) < 2:
        return None
    
    # Sort roots and identify true vacuum (lowest V), false vacuum (highest V)
    roots = sorted(roots)
    V_vals = [V(r) for r in roots]
    
    # True vacuum = global minimum
    idx_tv = np.argmin(V_vals)
    phi_tv = roots[idx_tv]
    
    # False vacuum = highest energy among minima
    # Find local minima (where d2V > 0)
    minima = [r for r in roots if d2V(r) > 0]
    
    if len(minima) < 2:
        return None
        
    V_minima = [V(r) for r in minima]
    idx_fv = np.argmax(V_minima)
    phi_fv = minima[idx_fv]
    
    # Barrier top (local maximum between tv and fv)
    maxima = [r for r in roots if d2V(r) < 0]
    if not maxima:
        return None
        
    # Find maximum between tv and fv
    candidates = [r for r in maxima if min(phi_tv, phi_fv) < r < max(phi_tv, phi_fv)]
    if not candidates:
        return None
        
    phi_top = candidates[0]  # Take first one
    
    return {
        'phi_tv': phi_tv,
        'phi_fv': phi_fv, 
        'phi_top': phi_top,
        'V_tv': V(phi_tv),
        'V_fv': V(phi_fv),
        'V_top': V(phi_top)
    }

def bounce_eom(y, xi, V_func, dV_func):
    """Flat-space O(4) bounce equation"""
    phi, dphi = y
    
    if xi < 1e-10:
        d2phi = dV_func(phi) / 4.0
    else:
        d2phi = dV_func(phi) - (3/xi) * dphi
    
    return [dphi, d2phi]

def shoot_bounce(phi_0, V_func, dV_func, phi_target, xi_max=100):
    """Shoot bounce from center to target"""
    xi = np.linspace(1e-6, xi_max, 5000)
    y0 = [phi_0, 0.0]
    
    try:
        sol = odeint(bounce_eom, y0, xi, args=(V_func, dV_func))
        phi = sol[:, 0]
        
        # Check convergence
        converged = abs(phi[-1] - phi_target) < 0.1
        return xi, phi, converged
    except:
        return None, None, False

def compute_flat_action(xi, phi, V_func, phi_fv):
    """Compute flat-space bounce action"""
    dphi = np.gradient(phi, xi)
    V_fv = V_func(phi_fv)
    
    # Mask for regions away from false vacuum
    mask = np.abs(phi - phi_fv) > 1e-3
    if np.sum(mask) < 10:
        return np.inf
    
    xi_eff = xi[mask]
    phi_eff = phi[mask]
    dphi_eff = np.gradient(phi_eff, xi_eff, edge_order=2)
    
    integrand = 2 * np.pi**2 * xi_eff**3 * (
        0.5 * dphi_eff**2 + V_func(phi_eff) - V_fv
    )
    
    return simpson(integrand, x=xi_eff)

def analyze_adw_configuration(v, lambda_, epsilon):
    """Analyze a single ADW configuration"""
    
    # Get potential functions
    V, dV, d2V = adw_potential_and_derivatives(v, lambda_, epsilon)
    
    # Find critical points
    crit = find_adw_critical_points(v, lambda_, epsilon)
    if crit is None:
        return None
    
    phi_tv = crit['phi_tv']
    phi_fv = crit['phi_fv']
    phi_top = crit['phi_top']
    
    # Energy difference
    Delta_V = crit['V_fv'] - crit['V_tv']
    if Delta_V <= 0:
        return None
    
    # CDL vs HM discriminator
    m_top_sq = abs(d2V(phi_top))
    H_fv_sq = (G_8PI/3) * crit['V_fv']
    
    ratio = m_top_sq / (4 * H_fv_sq) if H_fv_sq > 0 else np.inf
    regime = "CDL" if ratio > 1 else "HM"
    
    # Thin-wall estimates
    # Surface tension (rough estimate)
    sigma = np.sqrt(2 * lambda_) * v**2 / 2
    R_star_TW = 3 * sigma / Delta_V if Delta_V > 0 else np.inf
    B_TW = (27 * np.pi**2 / 2) * (sigma**4 / Delta_V**3) if Delta_V > 0 else np.inf
    
    # Try to find numerical bounce
    B_flat = None
    for phi_0 in np.linspace(phi_tv + 0.1, phi_top - 0.1, 20):
        xi, phi, converged = shoot_bounce(phi_0, V, dV, phi_fv)
        if converged:
            B_flat = compute_flat_action(xi, phi, V, phi_fv)
            break
    
    return {
        'params': {'v': v, 'lambda': lambda_, 'epsilon': epsilon},
        'critical_points': crit,
        'Delta_V': Delta_V,
        'sigma': sigma,
        'R_star_TW': R_star_TW,
        'B_TW': B_TW,
        'B_flat': B_flat,
        'm_top_sq': m_top_sq,
        'H_fv_sq': H_fv_sq,
        'ratio': ratio,
        'regime': regime
    }

def working_parameter_sweep():
    """Parameter sweep with working ranges"""
    
    results = []
    
    print("ADW Working Parameter Sweep")
    print("=" * 60)
    
    # More reasonable parameter ranges
    v_vals = [1.5, 2.0, 3.0]
    lambda_vals = [0.01, 0.05, 0.1, 0.2]
    epsilon_vals = [0.001, 0.005, 0.01, 0.02, 0.05]
    
    for v in v_vals:
        for lambda_ in lambda_vals:
            for epsilon in epsilon_vals:
                print(f"\nTesting v={v}, λ={lambda_}, ε={epsilon}")
                
                result = analyze_adw_configuration(v, lambda_, epsilon)
                
                if result:
                    results.append(result)
                    
                    print(f"  ✓ Found configuration:")
                    print(f"    φ_tv = {result['critical_points']['phi_tv']:.3f}")
                    print(f"    φ_fv = {result['critical_points']['phi_fv']:.3f}")
                    print(f"    ΔV = {result['Delta_V']:.3e}")
                    print(f"    R*_TW = {result['R_star_TW']:.3e}")
                    print(f"    B_TW = {result['B_TW']:.3e}")
                    if result['B_flat']:
                        print(f"    B_flat = {result['B_flat']:.3e}")
                    print(f"    m²/4H² = {result['ratio']:.2f}")
                    print(f"    Regime: {result['regime']}")
                else:
                    print(f"  ✗ Failed to find valid configuration")
    
    print(f"\n" + "=" * 60)
    print(f"Found {len(results)} valid configurations")
    
    # Categorize results
    cdl_results = [r for r in results if r['regime'] == 'CDL']
    hm_results = [r for r in results if r['regime'] == 'HM']
    
    print(f"CDL configurations: {len(cdl_results)}")
    print(f"HM configurations: {len(hm_results)}")
    
    # Save results
    with open('adw_working_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot regime map 
    plot_regime_map(results)
    
    return results

def plot_regime_map(results):
    """Plot regime map showing CDL vs HM discrimination"""
    
    # Separate CDL and HM results
    cdl_results = [r for r in results if r['regime'] == 'CDL']
    hm_results = [r for r in results if r['regime'] == 'HM']
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Extract data for plotting
    if cdl_results:
        cdl_ratios = [r['ratio'] for r in cdl_results]
        cdl_H_fv = [4*r['H_fv_sq'] for r in cdl_results]
        cdl_m_top = [r['m_top_sq'] for r in cdl_results]
        
        ax.scatter(cdl_H_fv, cdl_m_top, c='blue', s=60, alpha=0.7, 
                  label=f'CDL (m²≥4H²): {len(cdl_results)} points', marker='o')
    
    if hm_results:
        hm_ratios = [r['ratio'] for r in hm_results]
        hm_H_fv = [4*r['H_fv_sq'] for r in hm_results]
        hm_m_top = [r['m_top_sq'] for r in hm_results]
        
        ax.scatter(hm_H_fv, hm_m_top, c='red', s=60, alpha=0.7,
                  label=f'HM (m²<4H²): {len(hm_results)} points', marker='s')
    
    # Plot the discrimination line m² = 4H²
    if cdl_results or hm_results:
        all_H = []
        if cdl_results:
            all_H.extend([4*r['H_fv_sq'] for r in cdl_results])
        if hm_results:
            all_H.extend([4*r['H_fv_sq'] for r in hm_results])
        
        H_range = np.linspace(min(all_H)*0.1, max(all_H)*2, 100)
        ax.plot(H_range, H_range, 'k--', alpha=0.8, linewidth=2, 
               label='CDL/HM boundary: m² = 4H²')
    
    ax.set_xlabel(r'$4H_{fv}^2$')
    ax.set_ylabel(r'$m_{top}^2$')
    ax.set_title('CDL vs Hawking–Moss Regimes in ADW Potential')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('fig_adw_working_regimes.png', dpi=300, bbox_inches='tight')
    print("Saved regime map to fig_adw_working_regimes.png")
    plt.show()

if __name__ == "__main__":
    results = working_parameter_sweep()