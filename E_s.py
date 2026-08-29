"""
图4：实际安全通信效率对比 (log10 Es vs Communication Distance)

三条曲线：
  - log10 Es0: SPDC-based DI-QSDC（文献原始协议）
  - log10 Es1: Single-photon DI-QSDC（文献当前协议）
  - log10 Es2: This work, 1SDI-QSDC（本协议，来自数据表）

参数: F=0.98, ηl=0.98, T=0.5, α=0.2 dB/km, R_rep=10MHz, p_spdc=1e-4

提交版：色盲友好配色、hero 曲线强调、矢量输出 (PDF/SVG) + 高分辨率 PNG。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

plt.rcParams['font.family'] = 'helvetica'
plt.rcParams['font.size'] = 22
plt.rcParams['axes.linewidth'] = 1.6
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.width'] = 1.6
plt.rcParams['ytick.major.width'] = 1.6
plt.rcParams['xtick.major.size'] = 7
plt.rcParams['ytick.major.size'] = 7
plt.rcParams['xtick.top'] = False
plt.rcParams['ytick.right'] = False

# ============================================================
# 1. 参数设置
# ============================================================
F = 0.98
eta_l = 0.98
alpha = 0.2
T = 0.5
R_rep = 10e6
p_spdc = 1e-4

# ============================================================
# 2. Cs2 原始数据 (This work, 1SDI-QSDC)
# ============================================================
cs2_data = {
    0: 0.63001609, 1: 0.59586148, 2: 0.56324408, 3: 0.53209472,
    4: 0.50234731, 5: 0.47393875, 6: 0.44680880, 7: 0.42089989,
    8: 0.39615709, 9: 0.37252789, 10: 0.34996219, 11: 0.32841211,
    12: 0.30783195, 13: 0.28817806, 14: 0.26940873, 15: 0.25148417,
    16: 0.23436635, 17: 0.21801896, 18: 0.20240733, 19: 0.18749834,
    20: 0.17326036, 21: 0.15966320, 22: 0.14667802, 23: 0.13427727,
    24: 0.12243465, 25: 0.11112503, 26: 0.10032443, 27: 0.09000995,
    28: 0.08015969, 29: 0.07075277, 30: 0.06176923, 31: 0.05319002,
    32: 0.04499694, 33: 0.03717261, 34: 0.02970044, 35: 0.02256457,
    36: 0.01574987, 37: 0.00924188, 38: 0.00302680,
}
cs2_L = np.array(list(cs2_data.keys()), dtype=float)
cs2_values = np.array(list(cs2_data.values()))

valid_idx = cs2_values > 0
valid_L = cs2_L[valid_idx]
valid_vals = cs2_values[valid_idx]
spline = UnivariateSpline(valid_L, valid_vals, s=0.001)

# ============================================================
# 3. 辅助函数
# ============================================================
def binary_entropy(x):
    x = np.clip(x, 1e-10, 1 - 1e-10)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def calc_cs_s1(L):
    # Single-photon DI-QSDC：heralded 架构，第一轮损耗被消除
    eta_t = 10 ** (-alpha * L / 10)
    S1 = 2 * np.sqrt(2) * (eta_l ** 2) * F
    val = max((S1 / 2) ** 2 - 1, 0)
    chi_S1 = binary_entropy((1 + np.sqrt(val)) / 2)
    Q_total = max(0.5 - eta_t * (eta_l ** 2) * (F ** 2 - 0.5), 0)
    return max(1 - binary_entropy(Q_total) - chi_S1, 0)


def calc_cs_s0(L):
    # SPDC-based DI-QSDC：无 heralded，两轮均受损耗影响
    eta_t = 10 ** (-alpha * L / 10)
    S1_orig = 2 * np.sqrt(2) * (eta_t ** 0.5) * (eta_l ** 2) * F
    val = max((S1_orig / 2) ** 2 - 1, 0)
    chi_S1_orig = binary_entropy((1 + np.sqrt(val)) / 2)
    Q_total_orig = np.clip(0.5 + 0.005 - (eta_t ** 3.5) * (eta_l ** 2) * (F ** 2 - 0.5), 0, 1)
    return max(1 - binary_entropy(Q_total_orig) - chi_S1_orig, 0)


def calc_cs_s2(L):
    return max(float(spline(L)), 0)


# ============================================================
# 4. Es = 0.25 * R_rep * P1 * Cs
# ============================================================
def calc_Es_s1(L):
    eta_t = 10 ** (-alpha * L / 10)
    P1 = eta_t * (T ** 2) * ((1 - T) ** 2)
    return 0.25 * R_rep * P1 * calc_cs_s1(L)


def calc_Es_s0(L):
    R_rep_eff = R_rep * p_spdc
    return 0.25 * R_rep_eff * calc_cs_s0(L)


def calc_Es_s2(L):
    eta_t = 10 ** (-alpha * L / 10)
    P1 = eta_t * (T ** 2) * ((1 - T) ** 2)
    return 0.25 * R_rep * P1 * calc_cs_s2(L)

# ============================================================
# 5. 生成曲线数据
# ============================================================
L_range = np.linspace(0, 40, 800)

Es0_curve = np.clip(np.array([calc_Es_s0(L) for L in L_range]), 1e-10, None)
Es1_curve = np.clip(np.array([calc_Es_s1(L) for L in L_range]), 1e-10, None)
Es2_curve = np.clip(np.array([calc_Es_s2(L) for L in L_range]), 1e-10, None)

# ============================================================
# 6. 配色（色盲友好，hero 强调）
# ============================================================
C_SPDC = 'black'     # Es0 基线（与 Cs 图一致）
C_SP   = '#D2691E'   # Es1 基线（与 Cs 图一致）
C_HERO = 'red'       # Es2 本工作（与 Cs 图一致）

# ============================================================
# 7. 绘图
# ============================================================
fig, ax = plt.subplots(figsize=(9.5, 6.5))

ax.plot(L_range, np.log10(Es0_curve), color=C_SPDC, linewidth=2.5, zorder=2,
        label=r'$\log_{10} E_{s0}$  SPDC-based DI-QSDC')
ax.plot(L_range, np.log10(Es1_curve), color=C_SP, linewidth=2.5, zorder=2,
        label=r'$\log_{10} E_{s1}$  Single-photon DI-QSDC')
ax.plot(L_range, np.log10(Es2_curve), color=C_HERO, linewidth=2.5, zorder=3,
        label=r'$\log_{10} E_{s2}$  This work (1SDI-QSDC)')

ax.set_xlabel(r'Communication distance $L$ (km)', fontsize=24, labelpad=10)
ax.set_ylabel(r'$\log_{10} E_s$', fontsize=24, labelpad=10)
ax.set_xlim(0, 40)
ax.set_ylim(0, 5.5)
ax.set_xticks(np.arange(0, 41, 5))
ax.set_yticks(np.arange(0, 5.6, 0.5))

ax.legend(loc='upper right', fontsize=12, frameon=True, framealpha=0.95,
          edgecolor='0.8', fancybox=False, handlelength=1.8, borderpad=0.5,
          labelspacing=0.5)

plt.tight_layout()
for ext, kw in [('png', dict(dpi=300)), ('pdf', {}), ('svg', {})]:
    plt.savefig(f'fig4_final.{ext}', bbox_inches='tight', **kw)
plt.close()
print('saved: fig4_final.png / .pdf / .svg')
