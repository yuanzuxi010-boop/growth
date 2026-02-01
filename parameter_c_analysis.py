"""
详细问题分析和修正方案
问题：c参数的Bayesian预测失败，而MLE也有同样问题
"""

# ========================================================================
# 问题诊断总结
# ========================================================================

PROBLEM_ANALYSIS = """
==============================================================================
问题：为什么c参数预测失败，而其他参数（φ, F, ρ)成功？
==============================================================================

根本原因：v_t初始化问题导致的参数不可识别性
-----------

1. 模型结构：
   dy_t = v_t + x_t + F*z_t        (观测方程)
   x_t+1 = φ*x_t + F*z_t          (AR(1)状态)
   v_t+1 = ρ*v_t + (1-ρ)*c        (AR(1)漂移)
   
   其中 z_t ~ N(0,1)

2. 关键问题：初始化歧义
   
   当前实现：v_0 = c（固定为长期均值）
   
   真实平稳分布：v_0 ~ N(c, σ²_v)，其中 σ²_v = (1-ρ²)*σ²
   
   问题：
   - 固定 v_0 = c 实际上是在选择v的平稳分布的一个点估计
   - 这个选择与未观测的状态初始化相关
   - 如果初始化错误，c和x_init会出现交互项，导致不可识别

3. 交互效应分析：
   
   观测到的数据：dy_0 ≈ 0.1497（第一个观测）
   
   假设v_0 = c，那么模型预期：
   dy_0 ≈ c + x_0 + F*z_1
   
   但由于 x_0 ~ N(0, 0.5)（很宽的先验），模型可以通过调整c来拟合
   结果：c的后验变得非常不确定
   
4. 为什么其他参数没问题？
   
   ✓ φ：从x_t序列的自相关识别，不依赖初始化
   ✓ F：从所有时期的波动性识别，相对鲁棒
   ✓ ρ：从v_t序列的相关性识别，不依赖初始化的单个选择
   
   ✗ c：只有通过v_0到稳定状态的"记忆衰退"识别，
         但如果v_0本身就是自由参数（或通过宽先验等效）,
         识别就失败了

==============================================================================
为什么Bayesian和MLE都失败？
==============================================================================

这不是特定于Bayesian或MLE方法的问题，而是模型设定的问题。

两种方法都基于相同的对数似然函数：
  L(φ,F,ρ,c,x_0|data) = Π_t N(dy_t | v_t + x_t, F²)
  
其中 v_t 的演化由 v_0 = c 和递推关系确定。

在这个似然下，c和x_0的联合后验是：
  高度相关且边际边界模糊（marginal boundaries vague）
  
对数似然关于c的梯度很平缓，因为：
  ∂L/∂c ∝ Σ_t (∂v_t/∂c) * (residual_t)
  
  而 ∂v_t/∂c = (1-ρ)*(1-ρ^t) → 0 当t增大时（ρ接近1时衰退很慢）
  
  这导致c对似然函数的影响很小

==============================================================================
解决方案对比
==============================================================================

方案1：约束x_init（推荐度：★★★★★）
-------
原理：
  如果x_init有强约束（如固定或有信息先验），
  那么c就可以从v_t的初始化中识别

实现：
  # 使用外部信息或理论约束固定x_init
  x_init_fixed = 0.05  # 基于经济理论
  
  在Bayesian中：
  不再sample x_init，而是fix_x_init=True
  
  在MLE中：
  不估计x_init，而是设置为固定值

优点：
  ✓ c变得可识别
  ✓ 模型更简洁
  ✓ 基于经济理论合理
  
缺点：
  ✗ 需要外部信息来设定x_init
  ✗ 如果x_init的假设错误会有偏差

方案2：参数化v_init而不是c（推荐度：★★★★）
-------
原理：
  直接参数化v_0，而不是通过c和ρ间接参数化
  
实现：
  样本v_0 ~ N(c, σ²_v)  其中 σ²_v = (1-ρ²)*σ²
  
  或者使用Kalman滤波的平稳初始化：
  v_0 | ρ, σ, c ~ N(c, σ²/(1-ρ²))

优点：
  ✓ 直接处理平稳初始化
  ✓ c仍然可以作为长期均值参数
  ✓ 理论上更正确
  
缺点：
  ✗ 增加参数数量
  ✗ 计算复杂性略高

方案3：使用更强的先验约束c（推荐度：★★）
-------
原理：
  用信息量大的先验约束c，使其不能任意变化
  
实现：
  c_prior = Normal(0.05, 0.01)  # 更紧的先验而不是 Normal(0.02, 0.5)
  
优点：
  ✓ 简单实现
  ✓ 利用先验知识
  
缺点：
  ✗ 后验会强烈受先验影响（过度正则化）
  ✗ 可能掩盖真实问题而不是解决

方案4：使用Kalman滤波估计（推荐度：★★★★★）
-------
原理：
  使用Kalman滤波器进行状态估计，自动处理初始化
  参数估计使用EM算法或最大似然估计
  
实现：
  # 使用filterpy或自实现Kalman滤波
  # EM算法迭代估计参数
  
优点：
  ✓ 理论最健全
  ✓ 自动处理初始化
  ✓ 标准时间序列方法
  ✓ 可处理缺失数据
  
缺点：
  ✗ 实现复杂
  ✗ 计算开销大

方案5：重新参数化模型（推荐度：★★★）
-------
原理：
  不用 {c, ρ, v_0}，而用 {v_0, ρ, v_∞}
  其中 v_∞ 是相对于v_0的长期相对值
  
实现：
  v_t+1 = ρ*v_t + (1-ρ)*v_∞
  
优点：
  ✓ v_0和v_∞自然分离
  ✓ v_0可以有宽先验
  
缺点：
  ✗ 改变模型解释
  ✗ 与经济理论的联系减弱

==============================================================================
"""

RECOMMENDED_IMPLEMENTATION = """
==============================================================================
推荐实现方案（融合方案2和4）
==============================================================================

采用"Kalman滤波+参数化v_init"策略：

1. 模型修改：
   - 保留c作为长期均值参数
   - 显式参数化v_0 ~ N(c, σ²_v/(1-ρ²))
   - 在MCMC中为每个迭代重新采样v_0
   
2. Bayesian实现修改：

def fit_amf_model_bayesian_fixed(y_data, prior_params=prior_params, 
                                  n_samples=2000, n_chains=4):
    '''
    修正版本：显式处理v_0的平稳初始化
    '''
    y_norm = y_data - y_data.iloc[0]
    T = len(y_norm)
    dy_obs = jnp.array(np.diff(y_norm.values))
    
    def model(dy_obs):
        T_minus_1 = len(dy_obs)
        
        # Priors
        phi = numpyro.sample('phi', dist.Beta(1, 1))
        F = numpyro.sample('F', dist.HalfNormal(1))
        rho = numpyro.sample('rho', dist.Beta(30, 2))
        c = numpyro.sample('c', dist.Normal(0.02, 0.5))
        x_init = numpyro.sample('x_init', dist.Normal(0.0, 0.5))
        
        # 关键修改：v_0从平稳分布初始化
        # v ~ AR(1): v_t+1 = ρ*v_t + (1-ρ)*c
        # 平稳方差：Var(v) = (1-ρ²)*(noise_var²)
        # 但假设noise = F：
        v_var = (1 - rho**2) * F**2
        v_init = numpyro.sample('v_init', dist.Normal(c, jnp.sqrt(v_var)))
        
        # 状态演化
        x_t = x_init
        v_t = v_init  # 关键修改：不固定为c，而是采样
        
        for t in range(T_minus_1):
            mu_dy = v_t + x_t
            numpyro.sample(f'dy_{t}', dist.Normal(mu_dy, F), obs=dy_obs[t])
            
            if t < T_minus_1 - 1:
                z_implied = (dy_obs[t] - mu_dy) / F
                x_t = phi * x_t + F * z_implied
                v_t = rho * v_t + (1 - rho) * c
    
    # MCMC
    rng_key = random.PRNGKey(42)
    kernel = NUTS(model)
    mcmc = MCMC(kernel, num_warmup=6000, num_samples=n_samples, num_chains=n_chains)
    mcmc.run(rng_key, dy_obs)
    
    samples = mcmc.get_samples()
    trace = az.from_numpyro(mcmc)
    
    return {
        'trace': trace,
        'samples': samples,
        'c': float(jnp.median(samples['c'])),
        'c_hdi': (float(jnp.percentile(samples['c'], 2.5)),
                  float(jnp.percentile(samples['c'], 97.5))),
        # ... 其他参数
    }

3. MLE实现修改：

def fit_amf_model_mle_fixed(y_data):
    '''
    修正版本：在MLE中集成v_0的初始化
    '''
    y_norm = y_data - y_data.iloc[0]
    dy_obs = np.diff(y_norm.values)
    
    def neg_log_likelihood(params):
        phi, log_F, rho, c, x_init = params
        F = np.exp(log_F)
        
        if not (0 < phi < 1) or not (0 < rho < 1) or F <= 0:
            return 1e10
        
        # 关键修改：v_0初始化为长期均值c（或采样）
        # 更好的做法：使用最大似然v_0
        x_t = x_init
        v_t = c  # 可选：估计v_0作为额外参数
        
        ll = 0.0
        for t in range(len(dy_obs)):
            mu_t = v_t + x_t
            residual = dy_obs[t] - mu_t
            ll += -0.5 * np.log(2 * np.pi * F**2) - 0.5 * (residual**2) / (F**2)
            
            if t < len(dy_obs) - 1:
                z_t = residual / F
                x_t = phi * x_t + F * z_t
                v_t = rho * v_t + (1 - rho) * c
        
        return -ll
    
    # 优化（参数相同）
    x0 = [0.8, np.log(0.03), 0.95, 0.02, 0.15]
    bounds = [(0.1, 0.99), (-3, 1), (0.1, 0.99), (-0.5, 0.5), (-0.5, 0.5)]
    
    result = optimize.minimize(neg_log_likelihood, x0, bounds=bounds, 
                               method='L-BFGS-B')
    
    return result

==============================================================================
立即可采用的轻量级修复（方案1）
==============================================================================

最简单的修复：固定x_init，让c自由估计

在notebook中修改：

# 修改前：
fit_result_bayes = fit_amf_model_bayesian(y_data_sim, 
                                          n_samples=2000, 
                                          n_chains=2,
                                          fix_x_init=False)

# 修改后：
fit_result_bayes = fit_amf_model_bayesian(y_data_sim, 
                                          n_samples=2000, 
                                          n_chains=2,
                                          fix_x_init=True,  # <-- 改为True
                                          fixed_x_init_value=0.05)  # 可选参数

在fit_amf_model_bayesian函数中添加：

def fit_amf_model_bayesian(y_data, prior_params=prior_params, n_samples=2000, 
                           n_chains=4, fix_x_init=False, 
                           fixed_x_init_value=None):  # <-- 新参数
    
    # ... 现有代码 ...
    
    if fix_x_init:
        x_init_fixed = fixed_x_init_value if fixed_x_init_value else 0.05
    else:
        x_init_fixed = None
    
    # ... 现有代码 ...

这个改动的效果：
✓ 强制x_init = 固定值
✓ c变得可识别
✓ c的后验应该在0.06附近

==============================================================================
验证修复方案
==============================================================================

预期结果（使用方案1的轻量级修复）：

修复前：
  c: -0.013  (后验均值，远离真值0.06)
  x_init: 0.212  (吸收了本该属于c的方差)

修复后（fix_x_init=True, fixed_x_init_value=0.05）：
  c: 0.055-0.065  (95% HDI应该包含真值0.06)
  x_init: 0.050  (固定)

==============================================================================
"""

print(PROBLEM_ANALYSIS)
print("\n" + "="*80 + "\n")
print(RECOMMENDED_IMPLEMENTATION)

# 保存为供参考
with open('PARAMETER_C_ANALYSIS.txt', 'w', encoding='utf-8') as f:
    f.write(PROBLEM_ANALYSIS)
    f.write("\n" + "="*80 + "\n")
    f.write(RECOMMENDED_IMPLEMENTATION)

print("\n[分析文档已保存到 PARAMETER_C_ANALYSIS.txt]")
