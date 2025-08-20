#!/usr/bin/env python3
"""
FRW evolution with kinematic w_eff for paper IV.3
Uses time-first dictionary: a = e^(-Φ), H = -Φ̇
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def evolve_frw_adw(Phi_in=2.5, t_max=10):
    """
    FRW evolution for ADW case (rapid approach to w=-1)
    Models field rolling into deep basin
    """
    
    def rhs(t, y):
        Phi, Phi_dot = y
        # Simple model: exponential relaxation to basin
        Phi_ddot = -2.0 * Phi_dot - 0.5 * (Phi - 2.0)  # Damped oscillator to Phi=2
        return [Phi_dot, Phi_ddot]
    
    sol = solve_ivp(rhs, [0, t_max], [Phi_in, 0], dense_output=True, rtol=1e-10)
    
    t = np.linspace(0, t_max, 200)
    y = sol.sol(t)
    Phi = y[0]
    Phi_dot = y[1]
    
    # Time-first dictionary
    a = np.exp(-Phi)
    H = -Phi_dot
    
    # Compute H_dot numerically
    dt = t[1] - t[0]
    H_dot = np.gradient(H, dt)
    
    # Kinematic w_eff
    w_eff = -1 - (2/3) * H_dot / (H**2 + 1e-10)
    
    return {
        't': t,
        'Phi': Phi,
        'Phi_dot': Phi_dot,
        'a': a,
        'H': H,
        'H_dot': H_dot,
        'w_eff': w_eff
    }

def evolve_frw_sbs(Phi_in=1.5, t_max=10):
    """
    FRW evolution for SBS case (slow roll from shoulder)
    Models field on flat shoulder rolling slowly
    """
    
    def rhs(t, y):
        Phi, Phi_dot = y
        # Slow roll on shoulder
        Phi_ddot = -3.0 * Phi_dot * 0.1 - 0.01  # Very weak force, strong friction
        return [Phi_dot, Phi_ddot]
    
    sol = solve_ivp(rhs, [0, t_max], [Phi_in, 0.1], dense_output=True, rtol=1e-10)
    
    t = np.linspace(0, t_max, 200)
    y = sol.sol(t)
    Phi = y[0]
    Phi_dot = y[1]
    
    # Time-first dictionary
    a = np.exp(-Phi)
    H = -Phi_dot
    
    # Compute H_dot
    dt = t[1] - t[0]
    H_dot = np.gradient(H, dt)
    
    # Kinematic w_eff
    w_eff = -1 - (2/3) * H_dot / (H**2 + 1e-10)
    
    return {
        't': t,
        'Phi': Phi,
        'Phi_dot': Phi_dot,
        'a': a,
        'H': H,
        'H_dot': H_dot,
        'w_eff': w_eff
    }

def main():
    """Generate FRW evolution data for both cases"""
    print("FRW Evolution with Kinematic w_eff")
    print("=" * 50)
    
    # ADW case
    print("\nADW case (rapid approach to basin):")
    adw = evolve_frw_adw(Phi_in=2.5)
    
    print(f"  Initial: Φ={adw['Phi'][0]:.3f}, H={adw['H'][0]:.3f}, w_eff={adw['w_eff'][0]:.3f}")
    print(f"  Final:   Φ={adw['Phi'][-1]:.3f}, H={adw['H'][-1]:.3f}, w_eff={adw['w_eff'][-1]:.3f}")
    
    # SBS case
    print("\nSBS case (slow roll from shoulder):")
    sbs = evolve_frw_sbs(Phi_in=1.5)
    
    print(f"  Initial: Φ={sbs['Phi'][0]:.3f}, H={sbs['H'][0]:.3f}, w_eff={sbs['w_eff'][0]:.3f}")
    print(f"  Final:   Φ={sbs['Phi'][-1]:.3f}, H={sbs['H'][-1]:.3f}, w_eff={sbs['w_eff'][-1]:.3f}")
    
    # Save data
    print("\nSaving FRW evolution data...")
    np.savez("frw_evolution_data.npz",
             t=adw['t'],  # Same time grid for both
             adw=adw,
             sbs=sbs)
    print("  Saved to frw_evolution_data.npz")
    
    # Create simple plots for verification
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    
    # ADW plots
    axes[0,0].plot(adw['t'], adw['Phi'])
    axes[0,0].set_title('ADW: Φ(t)')
    axes[0,0].set_xlabel('t')
    
    axes[0,1].plot(adw['t'], adw['H'])
    axes[0,1].set_title('ADW: H(t)')
    axes[0,1].set_xlabel('t')
    
    axes[0,2].plot(adw['t'], adw['w_eff'])
    axes[0,2].set_title('ADW: w_eff(t)')
    axes[0,2].set_xlabel('t')
    axes[0,2].axhline(-1, ls='--', alpha=0.3)
    
    # SBS plots
    axes[1,0].plot(sbs['t'], sbs['Phi'])
    axes[1,0].set_title('SBS: Φ(t)')
    axes[1,0].set_xlabel('t')
    
    axes[1,1].plot(sbs['t'], sbs['H'])
    axes[1,1].set_title('SBS: H(t)')
    axes[1,1].set_xlabel('t')
    
    axes[1,2].plot(sbs['t'], sbs['w_eff'])
    axes[1,2].set_title('SBS: w_eff(t)')
    axes[1,2].set_xlabel('t')
    axes[1,2].axhline(-1, ls='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('frw_evolution_check.png', dpi=150, bbox_inches='tight')
    print("  Verification plot saved to frw_evolution_check.png")
    
    print("\n✓ FRW data generation complete!")

if __name__ == "__main__":
    main()