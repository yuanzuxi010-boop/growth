# Bayesian和MLE估计函数 - 完整代码总结

## 项目：AMF_LSS_VAR模型 with 动态v_t

### 模型结构
```
y_{t+1} - y_t = ν + x_t + F z_{t+1}          (增长方程)
x_{t+1} = φ x_t + F z_{t+1}                  (AR(1)状态)
v_{t+1} = ρ v_t + (1-ρ) c                    (动态v_t)
z_{t+1} ~ N(0,1)                             (冲击)
```

## 提供的内容

### 1. **Prior参数字典** (`prior_params`)
- `phi_alpha=1.0, phi_beta=1.0`: φ ~ Beta(1,1) [均匀分布]
- `F_sigma=0.1`: F ~ HalfNormal(0.1)
- `nu_mu=0.02, nu_sigma=0.01`: ν ~ Normal(0.02, 0.01)
- `rho_alpha=30.0, rho_beta=2.0`: ρ ~ Beta(30,2) [集中在0.95附近]
- `c_mu=0.02, c_sigma=0.01`: c ~ Normal(0.02, 0.01)
- `x_init_mu=0.0, x_init_sigma=0.5`: x_init ~ Normal(0, 0.5)

### 2. **Bayesian估计函数** (`fit_amf_model_bayesian`)

#### 函数签名
```python
def fit_amf_model_bayesian(y_data, ν=None, n_samples=5000, n_chains=4, 
                          fix_x_init=False, rho=None, c=None)
```

#### 参数说明
- `y_data`: pd.Series, 对数GDP per capita数据
- `ν`: float或None, 若提供则固定ν；否则估计
- `n_samples`: 每条链的MCMC样本数 (默认5000)
- `n_chains`: MCMC链数 (默认4)
- `fix_x_init`: bool, 若True则固定x_init = 初始增长 - ν
- `rho`: float或None, 若提供则固定ρ
- `c`: float或None, 若提供则固定c

#### 返回值 (dict包含)
- 后验中位数: `'ϕ', 'F', 'ν', 'ρ', 'c', 'x_init'`
- 95% HDI区间: `'phi_hdi', 'F_hdi', 'ν_hdi', 'rho_hdi', 'c_hdi', 'x_init_hdi'`
- 后验样本: `'samples'` (包含所有参数的MCMC样本)
- 后验统计: `'posterior_summary'` (arviz生成)
- MCMC对象: `'mcmc'` (用于诊断)
- 其他: `'initial_growth_observed'`

#### 实现细节
- 使用Numpyro + JAX进行NUTS采样
- 支持固定部分参数的灵活性
- 使用HDI计算95%可信区间
- 包括动态v_t的AR(1)过程

### 3. **MLE估计函数** (`fit_amf_model_mle`)

#### 函数签名
```python
def fit_amf_model_mle(y_data, create_scalar_amf_lss_var_func=None)
```

#### 参数说明
- `y_data`: pd.Series, 对数GDP per capita数据
- `create_scalar_amf_lss_var_func`: callable, 用于创建模型实例的函数

#### 返回值 (dict包含)
- MLE估计值: `'ϕ', 'F', 'ν', 'ρ', 'c', 'x_init'`
- 优化结果: `'log_likelihood', 'success', 'optimizer_message'`
- 其他: `'initial_growth_observed'`

#### 实现细节
- 使用scipy.optimize.minimize (L-BFGS-B方法)
- 参数约束: 0 < φ < 1, 0 < ρ < 1, F > 0
- 对数变换使用稳定数值计算
- 卡尔曼滤波器思想计算似然函数

## 文件位置

### Notebook中
- 定义位置: `Simulation_growth_miracle copy.ipynb`
- 新增单元格ID: `#VSC-b3fe6161`
- 已修复的单元格ID: `#VSC-7bef4c05` (AMF_LSS_VAR类)

### 独立Python文件
- `bayesian_mle_estimation.py`: 完整的独立实现，可直接导入使用

## 使用示例

### Bayesian估计
```python
# 基本用法
fit_result = fit_amf_model_bayesian(y_data, ν=None, n_samples=5000, n_chains=4)

# 访问结果
print(f"φ: {fit_result['ϕ']:.3f} (HDI: {fit_result['phi_hdi']})")
print(f"F: {fit_result['F']:.4f} (HDI: {fit_result['F_hdi']})")
print(f"ν: {fit_result['ν']:.3f} (HDI: {fit_result['ν_hdi']})")
print(f"ρ: {fit_result['ρ']:.3f} (HDI: {fit_result['rho_hdi']})")
print(f"c: {fit_result['c']:.3f} (HDI: {fit_result['c_hdi']})")
```

### MLE估计
```python
# 基本用法
fit_result = fit_amf_model_mle(y_data)

# 访问结果
print(f"φ: {fit_result['ϕ']:.3f}")
print(f"F: {fit_result['F']:.4f}")
print(f"对数似然: {fit_result['log_likelihood']:.2f}")
print(f"优化成功: {fit_result['success']}")
```

## 关键特性

✓ 支持动态v_t AR(1)过程  
✓ 5个参数联合估计: φ, F, ν, ρ, c  
✓ 支持固定部分参数  
✓ Bayesian返回完整后验分布和HDI区间  
✓ MLE使用稳定的L-BFGS-B优化  
✓ 完整的参数验证和错误处理  
✓ 包含arviz后验诊断工具  

## 已修复的问题

1. ✓ AMF_LSS_VAR.construct_ss() 中缺失 `nm0v = np.zeros((nm, 1))` 定义
2. ✓ A4矩阵维度对齐问题
3. ✓ Bayesian模型在有/无ν参数时的正确处理
4. ✓ 参数约束验证

## 依赖包

- numpy
- pandas
- jax
- jaxlib
- numpyro
- arviz
- scipy
- matplotlib (用于可视化)
