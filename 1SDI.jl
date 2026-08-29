include("qnpa.jl")
using LinearAlgebra

function xlog2x(x)
    if x < 0 || x > 1
        0.0
    elseif x == 0 || x == 1
        0.0
    else
        -x * log2(x)
    end
end

function hshannon(prob)
    sum(xlog2x.(prob))
end

# ---------- POVM: Alice (trusted) ----------
function A(a, x, η, p)
    if x == 1
        A1 = [1 0; 0 0]
        A2 = [0 0; 0 1]
    elseif x == 2
        A1 = 0.5 .* [1 -1; -1 1]
        A2 = 0.5 .* [1 1; 1 1]
    elseif x == 3
        A1 = 0.5 .* [1 -im; im 1]
        A2 = 0.5 .* [1 im; -im 1]
    else
        error("Invalid setting x = $x")
    end
    A_mat = 1/(1-(1-η)*(1-p)^2) .* (η*(1-p) .* A1 + p .* I(2))
    A_mat = (2-a) .* A_mat + (a-1) .* (I(2) .- A_mat)
    return A_mat
end

# ---------- POVM: Bob (untrusted) ----------
function B(b, y, η, p)
    if y == 1
        B1 = [1 0; 0 0]
        B2 = [0 0; 0 1]
    elseif y == 2
        B1 = 0.5 .* [1 -1; -1 1]
        B2 = 0.5 .* [1 1; 1 1]
    elseif y == 3
        B1 = 0.5 .* [1 -im; im 1]
        B2 = 0.5 .* [1 im; -im 1]
    else
        error("Invalid setting y = $y")
    end
    
    if b == 1
        B_mat = η*(1-p) .* B1 + (1-η)*p*(1-p) .* I(2)
    elseif b == 2
        B_mat = η*(1-p) .* B2 + (1-η)*p*(1-p) .* I(2)
    else
        B_mat = (η*p + (1-η)*(p^2 + (1-p)^2)) .* I(2)
    end
    return B_mat
end

# ---------- Noisy Bell state ----------
function rho_bell_noisy(x)
    ϕp = [1 0 0 1; 0 0 0 0; 0 0 0 0; 1 0 0 1]/2
    ϕm = [1 0 0 -1; 0 0 0 0; 0 0 0 0; -1 0 0 1]/2
    ψp = [0 0 0 0; 0 1 1 0; 0 1 1 0; 0 0 0 0]/2
    ψm = [0 0 0 0; 0 1 -1 0; 0 -1 1 0; 0 0 0 0]/2
    return x * ϕp + (1 - x)/3 * (ψp + ϕm + ψm)
end

# ---------- Joint probability ----------
function pr(a, b, x, y, ρ, ηA, ηB, p)
    real(tr(ρ * kron(A(a, x, ηA, p), B(b, y, ηB, p))))
end

# ---------- ⟨I ⊗ N_{∅|y}⟩: Bob no-click probability for setting y ----------
function prob_no_click(ρ, ηB, y, p)
    real(tr(ρ * kron(I(2), B(3, y, ηB, p))))
end

# ---------- H(A): marginal entropy ----------
function H_A(ρ, ηA, p)
    prob1 = tr(ρ * kron(A(1, 1, ηA, p), I(2)))
    prob2 = tr(ρ * kron(A(2, 1, ηA, p), I(2)))
    return hshannon([prob1, prob2])
end

# ---------- H(A|E): NPA + BFF lower bound ----------
function hae(ρ, ηA_local, ηB_local, ηA_full, ηB_full, p, v; 
             level=1, m=5, localizing=false, use_steering_in_SDP=true)
    
    # Alice: 2 outcomes, 3 settings (X=1, Y=2, Z=3)
    PA = projector(1, 1:2, 1:3, full=true)
    # Bob: 3 outcomes (0,1,∅), 3 settings
    PB = projector(2, 1:3, 1:3, full=true)
    
    constr(a,b,x,y) = [PA[a,x]*PB[b,y], pr(a,b,x,y,ρ,ηA_full,ηB_full,p)]
    
    # av_eq: 所有 x∈{1,2}, y∈{1,2} 的联合概率约束
    av_eq = [
        # x=1 (Alice Z), y=1 (Bob Z)
        constr(1,1,1,1), constr(1,2,1,1), constr(2,1,1,1), constr(2,2,1,1), constr(1,3,1,1),
        # x=1 (Alice Z), y=2 (Bob X)
        constr(1,1,1,2), constr(1,2,1,2), constr(2,1,1,2), constr(2,2,1,2), constr(1,3,1,2),
        # x=2 (Alice X), y=1 (Bob Z)
        constr(1,1,2,1), constr(1,2,2,1), constr(2,1,2,1), constr(2,2,2,1), constr(1,3,2,1),
        # x=2 (Alice X), y=2 (Bob X)
        constr(1,1,2,2), constr(1,2,2,2), constr(2,1,2,2), constr(2,2,2,2), constr(1,3,2,2),     
    ]
    
    # op_eq: 基两两反对易 {σ_i, σ_j} = 0
    op_eq = [
        # {Z, X} = 0  (x=1 vs x=2)
        (PA[1,1]-PA[2,1])*(PA[1,2]-PA[2,2]) + (PA[1,2]-PA[2,2])*(PA[1,1]-PA[2,1]),
    ]
    
    # Ms: 仍然只取 x=1（Z基），密钥提取逻辑完全不变
    Ms = [PA[1,1] PA[2,1]]
    
    # av_ge: steering inequality 作为内层 SDP 约束
    av_ge = 0
    if use_steering_in_SDP
        c = 1.0 / sqrt(2.0)
        # =====================================================================
        # BUG FIX 1: Y基 (y=3) 必须用异号关联！
        # |phi+> = (|+i,-i> + |-i,+i>)/sqrt(2)，所以 Alice b 对应 Bob 3-b
        # =====================================================================
        steering_poly = sum(PA[b,1] * PB[b,1] for b in 1:2) +      # Z基: 同号
                        sum(PA[b,2] * PB[b,2] for b in 1:2) +      # X基: 同号
                        sum(PA[b,3] * PB[3-b,3] for b in 1:2) +    # Y基: 异号 !!! FIX !!!
                        c * sum(PB[3,y] for y in 1:3)              # no-click项
        
        # =====================================================================
        # BUG FIX 2: av_ge 方向修正！
        # 原代码: [[-steering_poly, -(1+sqrt(2))]]  表示 <S> <= 1+sqrt(2)  (上界约束，反了！)
        # 修正后: [[steering_poly, 1+sqrt(2)]]    表示 <S> >= 1+sqrt(2)  (下界约束，正确)
        # =====================================================================
        av_ge = [[steering_poly, 1 + sqrt(2)]]
    end
    
    if localizing == true
        return HAE_fast1(Ms, av_eq, level, m; op_eq=op_eq, av_ge=av_ge)
    else
        return HAE_fast2(Ms, av_eq, level, m; op_eq=op_eq, av_ge=av_ge)
    end
end

# ---------- Loss-tolerant linear steering witness (3 bases: X, Y, Z) ----------
function steering_witness_linear(ρ, η, p)   # 三个参数
    c = 1.0 / sqrt(2.0)

    S = 0.0
    for y in [1, 2, 3]          # Z=1, X=2, Y=3
        for b in [1, 2]
            if y == 3
                S += pr(b, 3-b, y, y, ρ, η, η, p)
            else
                S += pr(b, b, y, y, ρ, η, η, p)
            end
        end
        S += c * prob_no_click(ρ, η, y, p)
    end

    threshold = 1.0 + 2.0 * c   # = 1 + sqrt(2)
    steering_ok = S > threshold
    return S, threshold, steering_ok
end

# ---------- 第二轮参数计算（D1-D4 BSM model） ----------

function second_round_parameters(v, ηl, L_AB, p_d)

    α = 0.2  # dB/km

    # Charlie 位于中间:
    # L_AC=L_BC=L_AB/2
    η_t = 10^(-α * (L_AB/2) / 10)


    # --------------------------------------------------
    # 单个光子从 Alice/Bob 到 Charlie 并被探测成功概率
    #
    # 一个光子:
    # local efficiency × channel transmission × Charlie detector efficiency
    #
    # ηs = ηl^2 ηt
    # --------------------------------------------------

    η_s = ηl^2 * η_t


    # --------------------------------------------------
    # 两个真实光子同时成功:
    #
    # ηweight = ηl^4 ηt^2
    #
    # 第一轮 Bell state + 第二轮两条退极化信道:
    #
    # v_eff = v^3
    #
    # --------------------------------------------------

    η_weight = ηl^4 * η_t^2

    v_eff = v^3


    # ==================================================
    # 1. True BSM events
    #
    # Charlie accepts ψ+ and ψ-
    #
    # correct:
    # ψ+
    #
    # error:
    # ψ-
    #
    # φ± discarded
    # ==================================================

    P_signal_success =
        η_weight * (1 + 2*v_eff) / 3


    P_signal_error =
        η_weight * (1 - v_eff) / 3



    # ==================================================
    # 2. One photon + one dark count
    #
    # D1-D4 detector model:
    #
    # one real click:
    # two possible dark detectors generate
    # ψ± coincidence
    #
    # P = 4 ηs(1-ηs)pd
    #
    # random bit:
    # error = 1/2
    # ==================================================

    P_one_dark =
        4 * η_s * (1 - η_s) * p_d


    P_on===

    Q_error =
        P_signal_error +
        P_one_dark_error +
        P_two_dark_error



    # ==================================================
    # QBER
    # ==================================================

    E = Q_error / Q


    return Q, E

end

# ---------- Main: steering gate + key rate ----------
function compute_all_quantities(ηl, v, L_AB, p; m=m)   # 新增 p 参数，删除内部 p=1e-6
    ρ_v = rho_bell_noisy(v)

    # ---- 第一轮：Loss-tolerant linear steering witness (3 bases) ----
    S, S_th, steering_ok = steering_witness_linear(ρ_v, ηl, p)   # 传入 p

    if !steering_ok
        return (I_AE=NaN, I_AB=NaN, Cs=NaN, Q=NaN, E=NaN, S=S, status="unsafe")
    end

    # ---- 第一轮：计算 I_AE (Eve side) ----
    H_A_v = H_A(ρ_v, ηl, p)
    H_AE_v = hae(ρ_v, ηl, ηl, ηl, ηl, p, v; m=m, use_steering_in_SDP=true)
    I_AE = H_A_v - H_AE_v

    # ---- 第二轮：计算 I_AB (通信互信息) ----
    Q, E = second_round_parameters(v, ηl, L_AB, p)
    H_E = hshannon([E, 1-E])
    I_AB = Q * (1 - H_E)

    # ---- 安全容量 ----
    Cs = I_AB - I_AE

    return (I_AE=I_AE, I_AB=I_AB, Cs=Cs, Q=Q, E=E, S=S, status="✓")
end

# ==================== RUN ====================
ηl = 0.98
v  = 0.98
p  = 1e-6
p_d = p 
L_AB_list = 0:40

m = 5

println("="^80)
println("  Cs = I_AB - I_AE")
println("  ηl = $ηl, v = $v, p_d = $p")
println("  导引阈值: S > $(round(1+sqrt(2), digits=4))  (3 bases: Z, X, Y)")
println("="^80)

println("\n--- m=$m ---")
for L in L_AB_list
    res = compute_all_quantities(ηl, v, L, p; m=m)
    if res.status == "unsafe"
        println("  L=$L | S=$(round(res.S, digits=6)) | unsafe → stop")
    else
        println("  L=$L | Cs=$(round(res.Cs, digits=8)) | I_AB=$(round(res.I_AB, digits=8)) | I_AE=$(round(res.I_AE, digits=8)) | Q=$(round(res.Q, digits=10)) | S=$(round(res.S, digits=6)) | E=$(round(res.E, digits=8))")
    end
end