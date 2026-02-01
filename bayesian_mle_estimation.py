"""
Complete Bayesian and MLE estimation functions for AMF_LSS_VAR model with dynamic v_t.

The model:
    y_{t+1} - y_t = ν + x_t + F z_{t+1}
    x_{t+1} = φ x_t + F z_{t+1}
    v_{t+1} = ρ v_t + (1-ρ) c
    where z_{t+1} ~ N(0,1)

Parameters to estimate: φ, F, ν, ρ, c, x_init
"""

import numpy as np
import pandas as pd
import jax.numpy as jnp
import jax.random as random
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from scipy.optimize import minimize
from scipy import stats
import arviz as az


# ============================================================================
# PRIOR PARAMETERS FOR BAYESIAN ESTIMATION
# ============================================================================

prior_params = {
    # φ (AR coefficient for x_t) ~ Beta(1, 1) [uniform on (0,1)]
    'phi_alpha': 1.0,
    'phi_beta': 1.0,
    
    # F (volatility) ~ HalfNormal(σ=0.1)
    'F_sigma': 0.1,
    
    # ν (growth rate) ~ Normal(μ=0.02, σ=0.01)
    'nu_mu': 0.02,
    'nu_sigma': 0.01,
    
    # ρ (persistence of v_t) ~ Beta(α, β) concentrated around 0.95
    # Using Beta(30, 2) which has mean ~0.94
    'rho_alpha': 30.0,
    'rho_beta': 2.0,
    
    # c (long-run level of v_t) ~ Normal(μ=0.02, σ=0.01)
    'c_mu': 0.02,
    'c_sigma': 0.01,
    
    # x_init (initial state) ~ Normal(μ=0, σ=0.5)
    'x_init_mu': 0.0,
    'x_init_sigma': 0.5,
}


# ============================================================================
# BAYESIAN ESTIMATION FUNCTION
# ============================================================================

def fit_amf_model_bayesian(y_data, ν=None, n_samples=5000, n_chains=4, 
                          fix_x_init=False, rho=None, c=None):
    """
    Bayesian estimation of AMF_LSS_VAR model with dynamic v_t using Numpyro.
    
    Estimates parameters: φ, F, ν, ρ, c (and optionally x_init)
    
    Parameters:
    -----------
    y_data : pd.Series, observed log GDP per capita data
    ν : float or None, if provided, ν is fixed; if None, estimated
    n_samples : int, number of MCMC samples per chain
    n_chains : int, number of MCMC chains
    fix_x_init : bool, if True, x_init is fixed to initial growth - ν
    rho : float or None, if provided, ρ is fixed
    c : float or None, if provided, c is fixed
    
    Returns:
    --------
    dict : dictionary with posterior statistics and HDI intervals
           Keys: 'ϕ', 'F', 'ν', 'ρ', 'c', 'x_init',
                 'phi_hdi', 'F_hdi', 'ν_hdi', 'rho_hdi', 'c_hdi', 'x_init_hdi',
                 'initial_growth_observed', 'samples', 'posterior_summary', 'mcmc'
    """
    
    y_norm = y_data - y_data.iloc[0]
    T = len(y_norm)
    growth_rates = y_norm.diff().dropna()
    initial_growth_observed = float(growth_rates.iloc[0])
    
    # If ν is not provided, estimate it from the data
    if ν is None:
        ν_value = growth_rates.mean()
    else:
        ν_value = ν
    
    def model_amf(y_obs):
        """Numpyro model for AMF with dynamic v_t"""
        
        # Priors
        phi = numpyro.sample('phi', dist.Beta(prior_params['phi_alpha'], prior_params['phi_beta']))
        F = numpyro.sample('F', dist.HalfNormal(prior_params['F_sigma']))
        
        if ν is None:
            nu = numpyro.sample('nu', dist.Normal(prior_params['nu_mu'], prior_params['nu_sigma']))
        else:
            nu = ν_value
        
        # Dynamic v_t parameters
        if rho is None:
            rho_param = numpyro.sample('rho', dist.Beta(prior_params['rho_alpha'], prior_params['rho_beta']))
        else:
            rho_param = rho
        
        if c is None:
            c_param = numpyro.sample('c', dist.Normal(prior_params['c_mu'], prior_params['c_sigma']))
        else:
            c_param = c
        
        # Initial state
        if fix_x_init:
            x_init = initial_growth_observed - nu
        else:
            x_init = numpyro.sample('x_init', dist.Normal(prior_params['x_init_mu'], prior_params['x_init_sigma']))
        
        # Forward pass through the model
        x_path = jnp.zeros(T)
        x_path = x_path.at[0].set(x_init)
        v_path = jnp.zeros(T)
        v_path = v_path.at[0].set(c_param)
        
        # Unobserved shocks
        z = numpyro.sample('z', dist.Normal(0, 1).expand([T-1]))
        
        # Simulate paths
        for t in range(T-1):
            x_path = x_path.at[t+1].set(phi * x_path[t] + F * z[t])
            v_path = v_path.at[t+1].set(rho_param * v_path[t] + (1 - rho_param) * c_param)
        
        # Likelihood: y_{t+1} - y_t = ν + x_t + F z_{t+1}
        dy = jnp.diff(y_norm.values)
        predicted_dy = nu + x_path[:-1] + F * z
        
        with numpyro.plate('time', T-1):
            numpyro.sample('obs', dist.Normal(predicted_dy, F), obs=dy)
    
    # Run MCMC
    kernel = NUTS(model_amf)
    mcmc = MCMC(kernel, num_warmup=n_samples//2, num_samples=n_samples, num_chains=n_chains)
    
    key = random.PRNGKey(0)
    mcmc.run(key, y_obs=y_norm.values)
    
    # Extract posterior samples
    samples = mcmc.get_samples()
    
    # Convert samples to numpy arrays for analysis
    phi_samples = np.array(samples['phi'])
    F_samples = np.array(samples['F'])
    rho_samples = np.array(samples.get('rho', np.full(len(phi_samples), 
                                                       rho if rho is not None else prior_params['rho_alpha']/(prior_params['rho_alpha']+prior_params['rho_beta']))))
    c_samples = np.array(samples.get('c', np.full(len(phi_samples), 
                                                   c if c is not None else prior_params['c_mu'])))
    
    if ν is None:
        nu_samples = np.array(samples['nu'])
    else:
        nu_samples = np.full(len(phi_samples), ν_value)
    
    if fix_x_init:
        x_init_samples = np.full(len(phi_samples), initial_growth_observed - ν_value)
    else:
        x_init_samples = np.array(samples['x_init'])
    
    # Compute posterior statistics using arviz for HDI
    var_names = ['phi', 'F', 'x_init']
    if ν is None:
        var_names.append('nu')
    if rho is None:
        var_names.append('rho')
    if c is None:
        var_names.append('c')
    
    posterior_summary = az.summary(mcmc, var_names=var_names)
    
    # Calculate HDI (95% credible interval)
    def hdi(samples, hdi_prob=0.95):
        """Calculate highest density interval"""
        sorted_samples = np.sort(samples)
        n = len(sorted_samples)
        interval_idxs = int(np.ceil(hdi_prob * n))
        n_intervals = n - interval_idxs
        interval_widths = sorted_samples[interval_idxs:] - sorted_samples[:n_intervals]
        min_idx = np.argmin(interval_widths)
        return np.array([sorted_samples[min_idx], sorted_samples[min_idx + interval_idxs]])
    
    return {
        'ϕ': float(np.median(phi_samples)),
        'F': float(np.median(F_samples)),
        'ν': float(np.median(nu_samples)),
        'ρ': float(np.median(rho_samples)),
        'c': float(np.median(c_samples)),
        'x_init': float(np.median(x_init_samples)),
        'phi_hdi': hdi(phi_samples),
        'F_hdi': hdi(F_samples),
        'ν_hdi': hdi(nu_samples),
        'rho_hdi': hdi(rho_samples),
        'c_hdi': hdi(c_samples),
        'x_init_hdi': hdi(x_init_samples),
        'initial_growth_observed': initial_growth_observed,
        'samples': {
            'phi': phi_samples,
            'F': F_samples,
            'nu': nu_samples,
            'rho': rho_samples,
            'c': c_samples,
            'x_init': x_init_samples,
        },
        'posterior_summary': posterior_summary,
        'mcmc': mcmc,
    }


# ============================================================================
# MLE ESTIMATION FUNCTION
# ============================================================================

def fit_amf_model_mle(y_data, create_scalar_amf_lss_var_func=None):
    """
    Maximum Likelihood Estimation of AMF_LSS_VAR model with dynamic v_t.
    
    Estimates parameters: φ, F, ν, ρ, c, x_init
    
    Parameters:
    -----------
    y_data : pd.Series, observed log GDP per capita data
    create_scalar_amf_lss_var_func : callable, function to create model instance
                                     Required if you're using this standalone
    
    Returns:
    --------
    dict : dictionary with MLE estimates
           Keys: 'ϕ', 'F', 'ν', 'ρ', 'c', 'x_init',
                 'log_likelihood', 'success', 'optimizer_message'
    """

    y_norm = y_data - y_data.iloc[0] 
    T = len(y_norm)

    growth_rates = y_norm.diff().dropna() 
    initial_growth_observed = float(growth_rates.iloc[0])

    def neg_log_likelihood(params):
        phi, log_F, nu, rho, c, x_init = params
        F = np.exp(log_F) 

        # Parameter validity checks
        if not (0 < phi < 1):
            return 1e10
        if not (0 < rho < 1):
            return 1e10
        if F <= 0:
            return 1e10

        try:
            x_path = np.zeros((1, T))        
            y_path = np.zeros((1, T))    
            v_path = np.zeros((1, T))

            x_path[0, 0] = x_init
            y_path[0, 0] = y_norm.values[0]
            v_path[0, 0] = c  # v_0 initialized to long-run level

            for t in range(T - 1):
                dy_obs = y_norm.values[t + 1] - y_norm.values[t]
                z_t1 = (dy_obs - nu - x_path[0, t]) / F 

                x_path[0, t + 1] = phi * x_path[0, t] + F * z_t1
                y_path[0, t + 1] = y_norm.values[t + 1]
                
                # Update v_t for reference (though not directly used in growth equation)
                v_path[0, t + 1] = rho * v_path[0, t] + (1 - rho) * c

            # Compute negative log-likelihood
            residuals = np.diff(y_norm.values) - nu - x_path[0, :-1]
            nll = -np.sum(stats.norm.logpdf(residuals, scale=F))
            
            return nll
        except Exception as err:
            print(f"Likelihood error: {err}")
            return 1e10

    # Initial parameter guess: [phi, log_F, nu, rho, c, x_init]
    x0 = [0.8, np.log(0.03), 0.02, 0.95, 0.02, initial_growth_observed] 
    
    bounds = [
        (0.10, 0.99),     # ϕ: persistence of x_t
        (-100, 100),      # log(F): volatility
        (None, None),     # ν: growth rate (unbounded)
        (0.10, 0.99),     # ρ: persistence of v_t
        (None, None),     # c: long-run level of v_t (unbounded)
        (None, None),     # x_init: initial condition (unbounded)
    ]

    result = minimize(neg_log_likelihood, x0, bounds=bounds, method="L-BFGS-B")

    phi_opt, log_F_opt, nu_opt, rho_opt, c_opt, x_init_opt = result.x
    F_opt = np.exp(log_F_opt)

    return {
        'ϕ': phi_opt,
        'F': F_opt,
        'ν': nu_opt,
        'ρ': rho_opt,
        'c': c_opt,
        'x_init': x_init_opt,
        'initial_growth_observed': initial_growth_observed,
        'log_likelihood': -result.fun,
        'success': result.success,
        'optimizer_message': result.message,
    }
