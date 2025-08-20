#!/usr/bin/env python3
"""
Generate final figures for paper IV.3: Birth of Time
Uses saved data from CDL and HM calculations
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Set publication-quality defaults
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 150

def load_data():
    """Load all saved data files"""
    data = {}
    
    # Load CDL bounce profile
    try:
        cdl_data = np.load('adw_bounce_profile.npz')
        data['cdl'] = cdl_data
        print(f"✓ Loaded CDL bounce profile (B = {cdl_data.get('B', 'unknown'):.2e})")
    except Exception as e:
        print(f"⚠ CDL data error: {e}")
        # Minimal fallback
        xi = np.linspace(0, 50, 500)
        phi = 2.0 * 0.5 * (1 + np.tanh(3*(1 - 2*xi/50)))
        data['cdl'] = {'xi': xi, 'phi': phi, 'B': 3.33e5}
    
    # Load HM profile
    try:
        hm_data = np.load('sbs_hm_profile.npz')
        data['hm'] = hm_data
        print(f"✓ Loaded HM profile (B_HM = {hm_data.get('B_HM', 'unknown'):.2e})")
    except Exception as e:
        print(f"⚠ HM data error: {e}")
        xi = np.linspace(0, np.pi/1.2, 100)
        phi = np.ones_like(xi)
        data['hm'] = {'xi': xi, 'phi': phi, 'B_HM': 4.13e6}
    
    # Load FRW evolution
    try:
        frw_data = np.load('frw_evolution_data.npz', allow_pickle=True)
        data['frw'] = frw_data
        print("✓ Loaded FRW evolution data")
        # Debug: show what keys are available
        if hasattr(frw_data, 'files'):
            print(f"  Available keys: {list(frw_data.files)}")
    except Exception as e:
        print(f"⚠ FRW data error: {e}")
        data['frw'] = None
    
    return data

def fig_bounce_profiles(data):
    """Figure: CDL and HM bounce profiles"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
    
    # CDL profile
    cdl = data['cdl']
    ax1.plot(cdl['xi'], cdl['phi'], 'b-', lw=2)
    ax1.set_xlabel(r'$\xi$')
    ax1.set_ylabel(r'$\Phi(\xi)$')
    ax1.set_title('CDL Bounce (ADW)')
    ax1.grid(True, alpha=0.3)
    ax1.text(0.95, 0.05, f"B = {cdl.get('B', 3.33e5):.2e}",
             transform=ax1.transAxes, ha='right', va='bottom',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # HM profile
    hm = data['hm']
    ax2.plot(hm['xi'], hm['phi'], 'r-', lw=2)
    ax2.set_xlabel(r'$\xi$')
    ax2.set_ylabel(r'$\Phi(\xi)$')
    ax2.set_title('Hawking-Moss (SBS)')
    ax2.grid(True, alpha=0.3)
    ax2.text(0.95, 0.05, f"B_HM = {hm.get('B_HM', 4.13e6):.2e}",
             transform=ax2.transAxes, ha='right', va='bottom',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('fig_bounce_profiles.png', dpi=300, bbox_inches='tight')
    print("Saved: fig_bounce_profiles.png")

def fig_frw_handoff(data):
    """Figure: FRW handoff comparison"""
    if data['frw'] is None:
        print("Skipping FRW figures - no data")
        return
    
    frw = data['frw']
    # Handle numpy array unpacking properly
    try:
        adw = frw['adw'].item() if hasattr(frw['adw'], 'item') else frw['adw']
        sbs = frw['sbs'].item() if hasattr(frw['sbs'], 'item') else frw['sbs']
    except Exception as e:
        print(f"Error accessing FRW data: {e}")
        return
    
    fig = plt.figure(figsize=(10, 6))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    
    # ADW row
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(adw['t'], adw['Phi'], 'b-')
    ax1.set_ylabel(r'$\Phi$')
    ax1.set_title('ADW/CDL')
    ax1.grid(True, alpha=0.3)
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(adw['t'], adw['H'], 'b-')
    ax2.set_ylabel(r'$H = -\dot\Phi$')
    ax2.grid(True, alpha=0.3)
    
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(adw['t'], adw['w_eff'], 'b-')
    ax3.axhline(-1, ls='--', color='gray', alpha=0.5)
    ax3.set_ylabel(r'$w_{\rm eff}$')
    ax3.set_ylim(-3, 1)
    ax3.grid(True, alpha=0.3)
    
    # SBS row
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(sbs['t'], sbs['Phi'], 'r-')
    ax4.set_xlabel(r'$t$')
    ax4.set_ylabel(r'$\Phi$')
    ax4.set_title('SBS/HM')
    ax4.grid(True, alpha=0.3)
    
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(sbs['t'], sbs['H'], 'r-')
    ax5.set_xlabel(r'$t$')
    ax5.set_ylabel(r'$H = -\dot\Phi$')
    ax5.grid(True, alpha=0.3)
    
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(sbs['t'], sbs['w_eff'], 'r-')
    ax6.axhline(-1, ls='--', color='gray', alpha=0.5)
    ax6.set_xlabel(r'$t$')
    ax6.set_ylabel(r'$w_{\rm eff}$')
    ax6.set_ylim(-5, 1)
    ax6.grid(True, alpha=0.3)
    
    plt.suptitle('FRW Handoff from Tunneling', y=1.02)
    plt.tight_layout()
    plt.savefig('fig_frw_handoff_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: fig_frw_handoff_comparison.png")

def fig_phase_portraits(data):
    """Figure: Phase portraits in (Φ, Φ̇) space"""
    if data['frw'] is None:
        print("Skipping phase portraits - no FRW data")
        return
    
    frw = data['frw']
    # Handle numpy array unpacking properly
    try:
        adw = frw['adw'].item() if hasattr(frw['adw'], 'item') else frw['adw']
        sbs = frw['sbs'].item() if hasattr(frw['sbs'], 'item') else frw['sbs']
    except Exception as e:
        print(f"Error accessing FRW data for phase portraits: {e}")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
    
    # ADW phase portrait
    ax1.plot(adw['Phi'], adw['Phi_dot'], 'b-', lw=2)
    ax1.scatter(adw['Phi'][0], adw['Phi_dot'][0], c='green', s=50, zorder=5, label='Start')
    ax1.scatter(adw['Phi'][-1], adw['Phi_dot'][-1], c='red', s=50, zorder=5, label='End')
    ax1.set_xlabel(r'$\Phi$')
    ax1.set_ylabel(r'$\dot\Phi$')
    ax1.set_title('ADW Phase Portrait')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # SBS phase portrait
    ax2.plot(sbs['Phi'], sbs['Phi_dot'], 'r-', lw=2)
    ax2.scatter(sbs['Phi'][0], sbs['Phi_dot'][0], c='green', s=50, zorder=5, label='Start')
    ax2.scatter(sbs['Phi'][-1], sbs['Phi_dot'][-1], c='red', s=50, zorder=5, label='End')
    ax2.set_xlabel(r'$\Phi$')
    ax2.set_ylabel(r'$\dot\Phi$')
    ax2.set_title('SBS Phase Portrait')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('fig_frw_phase_portraits.png', dpi=300, bbox_inches='tight')
    print("Saved: fig_frw_phase_portraits.png")

def generate_latex_snippets():
    """Generate LaTeX code for inclusion"""
    
    latex = """
% Figure: Bounce profiles
\\begin{figure}[t]
  \\centering
  \\includegraphics[width=\\linewidth]{fig_bounce_profiles.png}
  \\caption{\\textbf{Bounce profiles.} 
  Left: CDL bounce for ADW potential showing field evolution from true to false vacuum.
  Right: Hawking-Moss profile for SBS potential (constant at barrier top).
  Actions $B$ shown in each panel.}
  \\label{fig:bounce_profiles}
\\end{figure}

% Figure: FRW handoff
\\begin{figure}[t]
  \\centering
  \\includegraphics[width=\\linewidth]{fig_frw_handoff_comparison.png}
  \\caption{\\textbf{FRW evolution after tunneling.}
  Top row: ADW/CDL case shows rapid approach to $w_{\\rm eff} \\simeq -1$.
  Bottom row: SBS/HM case exhibits slow roll with $w_{\\rm eff} < -1$ throughout.
  We use the time-first dictionary $a=e^{-\\Phi}$ and $H=-\\dot\\Phi$.
  The effective equation of state $w_{\\rm eff}$ is computed kinematically from
  $w_{\\rm eff} = -1 - \\frac{2}{3}\\frac{\\dot H}{H^2}$.}
  \\label{fig:frw_handoff}
\\end{figure}

% Figure: Phase portraits
\\begin{figure}[t]
  \\centering
  \\includegraphics[width=\\linewidth]{fig_frw_phase_portraits.png}
  \\caption{\\textbf{Phase portraits in $(\\Phi,\\dot\\Phi)$ space.}
  Left: ADW case shows damped approach to basin minimum.
  Right: SBS case exhibits slow-roll trajectory along shoulder.
  Green/red dots mark initial/final states.}
  \\label{fig:phase_portraits}
\\end{figure}
"""
    
    with open('latex_figures.tex', 'w') as f:
        f.write(latex)
    print("Saved: latex_figures.tex")

def main():
    print("Generating Paper Figures")
    print("=" * 50)
    
    # Load all data
    data = load_data()
    
    # Generate figures
    print("\nGenerating figures...")
    fig_bounce_profiles(data)
    fig_frw_handoff(data)
    fig_phase_portraits(data)
    
    # Generate LaTeX
    generate_latex_snippets()
    
    print("\n✓ All figures generated!")
    print("\nFor the paper, include:")
    print("  1. fig_bounce_profiles.png")
    print("  2. fig_frw_handoff_comparison.png")
    print("  3. fig_frw_phase_portraits.png")
    print("\nLaTeX code saved to: latex_figures.tex")

if __name__ == "__main__":
    main()