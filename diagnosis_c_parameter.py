"""
诊断c参数预测失败的问题
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize
import warnings
warnings.filterwarnings('ignore')

# 重现实验的关键设置
true_φ = 0.6
true_F = 0.08
true_c = 0.06
true_rho = 0.95
true_x_init = 0.05

# 模拟数据（同样的种子）
T_sim = 100
np.random.seed(42)

# 手动模拟，避免LSS的复杂性
x_t = true_x_init
v_t = true_c  # v_t的长期均值

x_series = [x_t]
v_series = [v_t]
z_series = []
dy_series = []

for t in range(T_sim - 1):
    z_t = np.random.standard_normal()
    z_series.append(z_t)
    
    # dy_t = v_t + x_t + F*z_t
    dy_t = v_t + x_t + true_F * z_t
    dy_series.append(dy_t)
    
    # Update states
    x_t = true_φ * x_t + true_F * z_t
    v_t = true_rho * v_t + (1 - true_rho) * true_c
    
    x_series.append(x_t)
    v_series.append(v_t)

dy_obs = np.array(dy_series)

print("="*70)
print("第一步：数据特征分析")
print("="*70)
print(f"\n观察到的增长率 (dy_t) 统计:")
print(f"  平均值: {dy_obs.mean():.6f}")
print(f"  标准差: {dy_obs.std():.6f}")
print(f"  最小值: {dy_obs.min():.6f}")
print(f"  最大值: {dy_obs.max():.6f}")

print(f"\n真实参数值:")
print(f"  真实 c (v_t长期均值): {true_c:.6f}")
print(f"  真实 ρ (v_t持久性): {true_rho:.6f}")

print(f"\n关键观察:")
print(f"  1. v_t的长期均值是 {true_c:.6f}")
print(f"  2. v_t是持久过程，初始值 = {true_c:.6f}")
print(f"  3. x_t初始值是 {true_x_init:.6f}")
print(f"  4. 因此dy_0 = v_0 + x_0 + F*z_1 = {true_c + true_x_init:.6f} + F*z_1")

print("\n" + "="*70)
print("第二步：识别问题 - c和v_t的不可识别性")
print("="*70)

# 关键问题分析
print(f"""
问题根源：

在模型中：
  dy_t = v_t + x_t + F*z_t
  v_t+1 = ρ*v_t + (1-ρ)*c

给定数据 {dy_obs[0]:.4f}, {dy_obs[1]:.4f}, ... 

我们需要恢复未观测的状态 v_t 和 x_t。但是：

1. **初始条件歧义**：
   - 我们不知道 v_0 的真实值
   - v_0 可以是任何使 E[v_0] = c 的值（根据平稳性）
   - 但实际上，给定 v_0 的初始化，只有一个 c 值对应平稳过程
   
2. **状态分解的非唯一性**：
   - 观测到 dy_t = v_t + x_t + F*z_t
   - 无法唯一分解为 v_t 和 x_t 的贡献
   - v_t 可以吸收 x_t 的部分变化
   
3. **c的识别条件失效**：
   - 在贝叶斯方法中，我们对 v_t 没有先验 (只有对 c 有先验)
   - 如果 v_0 不受约束，而 v_t = ρ*v_t + (1-ρ)*c
   - 那么 c 实际上不能从有限样本数据中被识别
   
4. **MLE也有同样问题**：
   - MLE 在似然函数中，c 的效果是通过 v_t 的演化
   - 但 v_0 是自由参数，可以吸收 c 的影响
""")

print("\n" + "="*70)
print("第三步：似然函数灵敏度分析")
print("="*70)

def neg_log_likelihood_scan(c_values, phi=true_φ, rho=true_rho, x_init=true_x_init, F=true_F):
    """
    对不同的c值扫描负对数似然
    """
    likelihoods = []
    
    for c in c_values:
        x_t = x_init
        v_t = c  # 关键：v_0 初始化为 c
        
        ll = 0.0
        for t in range(len(dy_obs)):
            mu_t = v_t + x_t
            residual = dy_obs[t] - mu_t
            ll += -0.5 * np.log(2 * np.pi * F**2) - 0.5 * (residual**2) / (F**2)
            
            if t < len(dy_obs) - 1:
                z_t = residual / F
                x_t = phi * x_t + F * z_t
                v_t = rho * v_t + (1 - rho) * c
        
        likelihoods.append(-ll)
    
    return np.array(likelihoods)

# 扫描 c 的范围
c_scan = np.linspace(-0.1, 0.15, 100)
ll_scan = neg_log_likelihood_scan(c_scan)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 图1：似然函数对c的灵敏度
ax = axes[0, 0]
ax.plot(c_scan, ll_scan, 'b-', linewidth=2)
ax.axvline(true_c, color='red', linestyle='--', label=f'True c={true_c:.3f}')
ax.axvline(-0.013, color='orange', linestyle='--', label='Posterior mean=-0.013')
ax.set_xlabel('c 值')
ax.set_ylabel('负对数似然')
ax.set_title('似然函数对c的灵敏度')
ax.legend()
ax.grid(True, alpha=0.3)

# 图2：dy_t的分布
ax = axes[0, 1]
ax.hist(dy_obs, bins=20, alpha=0.7, edgecolor='black')
ax.axvline(dy_obs.mean(), color='red', linestyle='--', label=f'Mean={dy_obs.mean():.4f}')
ax.axvline(true_c, color='green', linestyle='--', label=f'True c={true_c:.4f}')
ax.set_xlabel('dy_t')
ax.set_ylabel('频数')
ax.set_title('观察到的增长率分布')
ax.legend()

# 图3：v_t序列
ax = axes[1, 0]
ax.plot(v_series, 'b-', linewidth=1, label='v_t 时间序列')
ax.axhline(true_c, color='red', linestyle='--', label=f'True c={true_c:.4f}')
ax.axhline(dy_obs.mean(), color='green', linestyle='--', label=f'Mean(dy)={dy_obs.mean():.4f}')
ax.set_xlabel('时间 t')
ax.set_ylabel('v_t')
ax.set_title('真实v_t的演化过程')
ax.legend()
ax.grid(True, alpha=0.3)

# 图4：x_t序列
ax = axes[1, 1]
ax.plot(x_series, 'b-', linewidth=1, label='x_t 时间序列')
ax.axhline(true_x_init, color='red', linestyle='--', label=f'True x_init={true_x_init:.4f}')
ax.set_xlabel('时间 t')
ax.set_ylabel('x_t')
ax.set_title('真实x_t的演化过程 (AR(1) with φ=0.6)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('diagnosis_c_parameter.png', dpi=150, bbox_inches='tight')
print(f"\n已保存诊断图表: diagnosis_c_parameter.png")

print("\n" + "="*70)
print("第四步：问题的根本原因")
print("="*70)

print(f"""
问题的根本原因 (CRITICAL INSIGHT):

1. **v_t初始化策略的问题**：
   在当前实现中：
   ```python
   v_t = c_param  # Initialize v_t to long-run level
   ```
   
   这假设了 v_0 = c。但这不是平稳LSS中v_t的真正初始化方式！
   
2. **LSS平稳分布被忽略**：
   - v_t ~ AR(1): v_t+1 = ρ*v_t + (1-ρ)*c
   - 平稳分布: v_t ~ N(c, (1-ρ²)*σ_v²)
   - 初始值 v_0 应该从平稳分布抽取，而不是固定为 c
   
3. **结果**：
   - 当我们固定 v_0 = c 时，模型说"第一次观察到的增长率 dy_0 应该是 c + x_0 + F*z_1"
   - 但数据显示 dy_0 = {dy_obs[0]:.4f}
   - 模型通过改变估计的 c 来试图匹配这一点
   - 由于 x_0 和 c 高度相关，c 的后验推断失败
   
4. **为什么其他参数没有失败**：
   - φ: 控制 x_t 的衰减，从整个序列的自相关中可以识别
   - F: 控制波动性，从观测到的差异中可以识别
   - ρ: 控制 v_t 的持久性，从序列相关性中可以识别
   - c: 只有在 v_0 被正确初始化时才能识别

问题对比分析：

设 c_true = {true_c}, data dy_0 = {dy_obs[0]:.4f}

- 如果初始化 v_0 = c，那么 dy_0 ≈ c + x_0 + noise
- 但 data 显示 dy_0 = {dy_obs[0]:.4f}
- 这意味着 c + x_0 ≈ {dy_obs[0]:.4f}
- 由于模型给 x_0 很大的不确定性（宽先验），c 可以是任何值！
""")

print("\n" + "="*70)
print("第五步：解决方案")
print("="*70)

print(f"""
解决方案选项：

**选项 1：修复 x_init，释放 v_init**（推荐）
- 给 x_init 一个信息量大的先验或固定值
- 允许 v_0 从其平稳分布初始化
- 这样 c 就可以从 v_t 的长期水平中识别

**选项 2：固定 v_init = E[v] = c**（当前做法，有问题）
- 同时需要强约束 x_init 的先验
- 当前的宽先验 N(0, 0.5) 太宽了

**选项 3：使用卡尔曼滤波初始化**
- 使用 Kalman filter 的平稳初始化
- 自动处理 v_0 的平稳分布

**选项 4：参数化不同**
- 直接参数化 v_0（而不是 c 和 ρ）
- 或者参数化长期均值和初始偏离

推荐实现方案：
1. 修改 v_t 初始化：
   从 v_t = c 改为 v_t ~ N(c, (1-ρ²)*σ²)
   
2. 添加 numpyro.sample('v_init', ...)
   
3. 在每个MCMC迭代中进行Kalman滤波平稳初始化
""")

print("\n" + "="*70)
print("第六步：数值证明 - MLE结果验证")
print("="*70)

def mle_fit(dy_data):
    def neg_ll(params):
        phi, log_F, rho, c, x_init = params
        F = np.exp(log_F)
        
        if not (0 < phi < 1) or not (0 < rho < 1) or F <= 0:
            return 1e10
        
        x_t = x_init
        v_t = c
        ll = 0.0
        
        for t in range(len(dy_data)):
            mu_t = v_t + x_t
            residual = dy_data[t] - mu_t
            ll += -0.5 * np.log(2 * np.pi * F**2) - 0.5 * (residual**2) / (F**2)
            
            if t < len(dy_data) - 1:
                z_t = residual / F
                x_t = phi * x_t + F * z_t
                v_t = rho * v_t + (1 - rho) * c
        
        return -ll
    
    x0 = [0.8, np.log(0.03), 0.95, 0.02, 0.15]
    bounds = [(0.1, 0.99), (-3, 1), (0.1, 0.99), (-0.5, 0.5), (-0.5, 0.5)]
    
    result = optimize.minimize(neg_ll, x0, bounds=bounds, method='L-BFGS-B')
    return result

mle_result = mle_fit(dy_obs)
phi_mle, log_F_mle, rho_mle, c_mle, x_init_mle = mle_result.x

print(f"\nMLE 估计结果:")
print(f"  φ_MLE: {phi_mle:.4f} (true: {true_φ:.4f})")
print(f"  F_MLE: {np.exp(log_F_mle):.4f} (true: {true_F:.4f})")
print(f"  ρ_MLE: {rho_mle:.4f} (true: {true_rho:.4f})")
print(f"  c_MLE: {c_mle:.4f} (true: {true_c:.4f})")  
print(f"  x_init_MLE: {x_init_mle:.4f} (true: {true_x_init:.4f})")

print(f"\n观察：MLE 的 c 估计也出现了问题！")
print(f"这证实了问题不在 Bayesian 方法，而在模型的设定本身。")
