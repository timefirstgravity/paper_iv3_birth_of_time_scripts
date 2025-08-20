# --- ADW bounce profile (standalone) ---
import numpy as np
import matplotlib.pyplot as plt

# adjust path if you store it elsewhere
adw = np.load("adw_bounce_profile.npz")   # requires keys: xi, phi
xi, phi = adw["xi"], adw["phi"]

plt.figure(figsize=(6,4))
plt.plot(xi, phi, lw=2)
plt.xlabel(r"$\xi$")
plt.ylabel(r"$\Phi(\xi)$")
plt.title("ADW: Flat-space/CDL Bounce Profile")
plt.tight_layout()
plt.savefig("fig_adw_bounce_profile.png", dpi=200)
plt.close()

# --- ADW potential landscape (standalone) ---
# Use the same potential & params you used in the paper’s ADW benchmark
v, lam, eps, V0 = 2.0, 0.05, 0.01, 0.0  # <-- update if needed

def V_adw(phi):
    # choose ONE convention and use it everywhere
    # (A) scripts' convention:
    return V0 + lam*(phi**2 - v**2)**2 + eps*phi
    # (B) TeX convention would be: V0 + 0.25*lam*(phi**2 - v**2)**2 + eps*phi

phi = np.linspace(-3*v, 3*v, 4000)
V = V_adw(phi)

# mark tv, fv, top if you saved them
# else, quick numerics to find them (optional)
from scipy.optimize import minimize_scalar
tv = minimize_scalar(lambda x: V_adw(x), bounds=(-1.5*v, -0.5*v), method="bounded").x
fv = minimize_scalar(lambda x: V_adw(x), bounds=( 0.5*v,  1.5*v), method="bounded").x
top = minimize_scalar(lambda x: -V_adw(x), bounds=(-0.5*v, 0.5*v), method="bounded").x

plt.figure(figsize=(6,4))
plt.plot(phi, V, lw=2)
for x, s, ls in [(tv,"tv","--"), (fv,"fv","--"), (top,"top",":")]:
    plt.axvline(x, ls=ls)
    plt.text(x, V_adw(x), s, ha="center", va="bottom")
plt.xlabel(r"$\Phi$")
plt.ylabel(r"$V(\Phi)$")
plt.title("ADW Potential")
plt.tight_layout()
plt.savefig("fig_adw_potential.png", dpi=200)
plt.close()
