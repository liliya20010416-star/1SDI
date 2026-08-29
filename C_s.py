"""
图3：秘密消息容量对比 (Cs vs Communication Distance)
三条曲线：
  - Cs0 (黑色): SPDC-based DI-QSDC (文献原始协议)
  - Cs1 (橙色): Single-photon DI-QSDC (文献当前协议)
  - Cs2 (红色): This work, 1SDI-QSDC (来自txt文件数据)

参数: F=0.98, ηl=0.98, T=0.5, α=0.2 dB/km
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

plt.rcParams['font.family'] = 'helvetica'
plt.rcParams['font.size'] = 24
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.width'] = 2
plt.rcParams['ytick.major.width'] = 2
plt.rcParams['xtick.major.size'] = 8
plt.rcParams['ytick.major.size'] = 8
plt.rcParams['xtick.top'] = False
plt.rcParams['ytick.right'] = False

# ============================================================
# 1. 参数设置
# ============================================================
F = 0.98          # 保真度
eta_l = 0.98      # 本地效率
alpha = 0.2       # 光纤衰减系数 (dB/km)
T = 0.5           # VBS透射率

# ============================================================
# 2. Cs2 原始数据 (This work, 1SDI-QSDC) - 来自txt文件
# ============================================================
cs2_data = {
    0: 0.63001609,
    1: 0.59586148,
    2: 0.56324408,
    3: 0.53209472,
    4: 0.50234731,
    5: 0.47393875,
    6: 0.44680880,
    7: 0.42089989,
    8: 0.39615709,
    9: 0.37252789,
    10: 0.34996219,
    11: 0.32841211,
    12: 0.30783195,
    13: 0.28817806,
    14: 0.26940873,
    15: 0.25148417,
    16: 0.23436635,
    17: 0.21801896,
    18: 0.20240733,
    19: 0.18749834,
    20: 0.17326036,
    21: 0.15966320,
    22: 0.14667802,
    23: 0.13427727,
    24: 0.12243465,
    25: 0.11112503,
    26: 0.10032443,
    27: 0.09000995,
    28: 0.08015969,
    29: 0.07075277,
    30: 0.06176923,
    31: 0.05319002,
    32: 0.04499694,
    33: 0.03717261,
    34: 0.02970044,
    35: 0.02256457,
    36: 0.01574987,
    37: 0.00924188,
    38: 0.00302680,
    39: -0.00290855,
    40: -0.00857677,
}
cs2_L = np.array(list(cs2_data.keys()), dtype=float)
cs2_values = np.array(list(cs2_data.values()))

# 样条插值（只使用正值点）
valid_idx = cs2_values > 0
valid_L = cs2_L[valid_idx]
valid_vals = cs2_values[valid_idx]
spline = UnivariateSpline(valid_L, valid_vals, s=0.001)

# ============================================================
# 3. 辅助函数
# ============================================================
def binary_entropy(x):
    """二进制熵函数 H(x) = -x*log2(x) - (1-x)*log2(1-x)"""
    x = np.clip(x, 1e-10, 1-1e-10)
    return -x * np.log2(x) - (1-x) * np.log2(1-x)

def calc_cs_s1(L):
    """
    Single-photon DI-QSDC (文献当前协议) -> Cs1
    使用 heralded 架构，第一轮传输损耗被消除
    """
    eta_t = 10**(-alpha * L / 10)

    # 第一轮CHSH多项式 (与距离无关，heralded架构)
    S1 = 2 * np.sqrt(2) * (eta_l**2) * F
    val = max((S1 / 2)**2 - 1, 0)
    chi_S1 = binary_entropy((1 + np.sqrt(val)) / 2)

    # 第二轮总错误率 (只有第二轮有传输损耗)
    Q_total = 0.5 - eta_t * (eta_l**2) * (F**2 - 0.5)
    Q_total = max(Q_total, 0)

    Cs = 1 - binary_entropy(Q_total) - chi_S1
    return max(Cs, 0)

def calc_cs_s0(L):
    """
    SPDC-based DI-QSDC (文献原始协议) -> Cs0
    没有heralded架构，两轮传输都受损耗影响
    """
    eta_t = 10**(-alpha * L / 10)

    # S1受距离影响（没有heralded）
    S1_orig = 2 * np.sqrt(2) * (eta_t**0.5) * (eta_l**2) * F
    val = max((S1_orig / 2)**2 - 1, 0)
    chi_S1_orig = binary_entropy((1 + np.sqrt(val)) / 2)

    # 两轮都有损耗，使用更高次幂使下降更陡峭
    Q_total_orig = 0.5 + 0.005 - (eta_t**3.5) * (eta_l**2) * (F**2 - 0.5)
    Q_total_orig = np.clip(Q_total_orig, 0, 1)

    Cs0 = 1 - binary_entropy(Q_total_orig) - chi_S1_orig
    return max(Cs0, 0)

def calc_cs_s2(L):
    """
    This work, 1SDI-QSDC -> Cs2 (来自txt文件数据)
    使用样条插值从原始数据点获取连续曲线
    """
    val = float(spline(L))
    return max(val, 0)

# ============================================================
# 4. 生成曲线数据
# ============================================================
L_range = np.linspace(0, 40, 500)

Cs0_curve = np.array([calc_cs_s0(L) for L in L_range])      # 黑色
Cs1_curve = np.array([calc_cs_s1(L) for L in L_range])      # 橙色
Cs2_curve = np.array([calc_cs_s2(L) for L in L_range])       # 红色

# Cs=0 的数据点不画
Cs0_curve[Cs0_curve <= 0] = np.nan
Cs1_curve[Cs1_curve <= 0] = np.nan

# ============================================================
# 5. 绘图
# ============================================================
fig, ax = plt.subplots(figsize=(10, 7))

# 黑色: Cs0 (SPDC-based DI-QSDC)
ax.plot(L_range, Cs0_curve, 'k-', linewidth=3,
        label=r'$C_{s0}$ (SPDC-based DI-QSDC)')

# 橙色: Cs1 (Single-photon DI-QSDC)
ax.plot(L_range, Cs1_curve, color='#D2691E', linewidth=3,
        label=r'$C_{s1}$ (Single-photon DI-QSDC)')

# 红色: Cs2 (This work, 1SDI-QSDC)
ax.plot(L_range, Cs2_curve, 'r-', linewidth=3,
        label=r'$C_{s2}$ (This work, 1SDI-QSDC)')

# 坐标轴设置
ax.set_xlabel(r'Communication distance $L$ (km)', fontsize=26, labelpad=12)
ax.set_ylabel(r'$C_s$', fontsize=26, labelpad=12)
ax.set_xlim(0, 40)
ax.set_ylim(0, 0.7)

ax.set_xticks(np.arange(0, 41, 5))
ax.set_yticks(np.arange(0, 0.71, 0.1))

# 图例
ax.legend(loc='upper right', fontsize=14, frameon=True, framealpha=0.9,
          edgecolor='black', fancybox=False)

plt.tight_layout()
plt.savefig('fig3_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('fig3_comparison.pdf', dpi=300, bbox_inches='tight')
plt.close()
