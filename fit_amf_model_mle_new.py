def fit_amf_model_mle(y_data):
    """
    Maximum Likelihood Estimation of AMF_LSS_VAR model with parameterized v_init.
    
    Estimates 6 parameters: φ, F, ν, ρ, c, v_init (and x_init makes 7 total)
    
    Model:
        dy_t = y_{t+1} - y_t = v_t + x_t + F z_{t+1}
        x_{t+1} = φ x_t + F z_{t+1}
        v_{t+1} = ρ v_t + (1-ρ) c
        
    where z_{t+1} ~ N(0, 1) are iid shocks
    
    v_init is initialized from the stationary distribution of v_t: N(c, sqrt((1-ρ²)F²))
    Both v_init and x_init are free parameters estimated from the data
    
    Parameters:
    -----------
    y_data : pd.Series
        Observed log GDP per capita data
    
    Returns:
    --------
    dict with keys:
        'ϕ'    - MLE estimate for AR(1) persistence of x_t
        'F'    - MLE estimate for volatility
        'ν'    - MLE estimate for constant growth rate
        'ρ'    - MLE estimate for AR(1) persistence of v_t
        'c'    - MLE estimate for long-run mean of v_t
        'x_init' - MLE estimate for initial condition of x_t
        'v_init' - MLE estimate for initial condition of v_t
        'log_likelihood' - log-likelihood at MLE
        'success'        - optimization success flag
        'optimizer_message' - optimization message from scipy
        'initial_growth_observed' - observed initial growth rate
    """
    from scipy.optimize import minimize
    import numpy as np
    from scipy import stats
    
    # Prepare data
    y_norm = y_data - y_data.iloc[0] if hasattr(y_data, 'iloc') else y_data - y_data[0]
    T = len(y_norm)
    
    growth_rates = np.diff(y_norm.values if hasattr(y_norm, 'values') else y_norm)
    initial_growth_observed = float(growth_rates[0])
    
    def neg_log_likelihood(params):
        """
        Compute negative log-likelihood for the state-space model
        
        params = [phi, log_F, nu, rho, c, x_init, v_init] (7 parameters)
        """
        phi, log_F, nu, rho, c, x_init, v_init = params
        F = np.exp(log_F)
        
        # Parameter validity checks
        if not (0 < phi < 1):
            return 1e10
        if not (0 < rho < 1):
            return 1e10
        if F <= 0:
            return 1e10
        
        try:
            # Initialize state variables
            x_t = x_init
            v_t = v_init  # Initialize v_t from parameter estimate
            
            # Compute log-likelihood
            log_likelihood = 0.0
            
            for t in range(T - 1):
                # Observed growth rate
                dy_obs = (y_norm.values[t + 1] - y_norm.values[t]) if hasattr(y_norm, 'values') else \
                         (y_norm[t + 1] - y_norm[t])
                
                # Expected growth: v_t + x_t + drift term
                mu_t = v_t + x_t
                
                # Log-likelihood contribution for observation t+1
                # dy_obs ~ N(nu + mu_t, F^2)
                residual = dy_obs - nu - mu_t
                log_likelihood += -0.5 * np.log(2 * np.pi * F**2) - 0.5 * (residual**2) / (F**2)
                
                # Update states for next time step using Kalman filter logic
                # The shock is inferred from observed growth
                z_t = (dy_obs - nu - mu_t) / F  # Implied shock
                
                x_t = phi * x_t + F * z_t
                v_t = rho * v_t + (1 - rho) * c
            
            # Check if likelihood is finite
            if not np.isfinite(log_likelihood):
                return 1e10
            
            return -log_likelihood  # Return negative log-likelihood for minimization
            
        except Exception as err:
            return 1e10
    
    # Initial parameter guesses: [phi, log_F, nu, rho, c, x_init, v_init]
    # v_init初始化为c（stationary distribution的均值）
    x0 = [0.8, np.log(0.03), 0.02, 0.95, 0.02, initial_growth_observed, 0.02]
    
    # Parameter bounds
    bounds = [
        (0.10, 0.99),     # ϕ: persistence of x_t (must be stationary)
        (-100, 100),      # log(F): volatility (unbounded in log space)
        (None, None),     # ν: constant drift (unbounded)
        (0.10, 0.99),     # ρ: persistence of v_t (must be stationary)
        (None, None),     # c: long-run level of v_t (unbounded)
        (None, None),     # x_init: initial condition (unbounded)
        (None, None),     # v_init: initial condition (unbounded)
    ]
    
    # Try multiple starting points for robustness
    best_result = None
    best_ll = np.inf
    
    starting_points = [
        x0,  # Default starting point
        [0.7, np.log(0.025), 0.015, 0.9, 0.015, initial_growth_observed * 0.8, initial_growth_observed * 0.8],
        [0.85, np.log(0.035), 0.025, 0.98, 0.025, initial_growth_observed * 1.2, initial_growth_observed * 1.2],
    ]
    
    for start_point in starting_points:
        try:
            result = minimize(
                neg_log_likelihood,
                start_point,
                bounds=bounds,
                method="L-BFGS-B",
                options={'ftol': 1e-10, 'maxiter': 5000}
            )
            
            if result.fun < best_ll:
                best_ll = result.fun
                best_result = result
        except Exception as e:
            continue
    
    if best_result is None:
        # If all optimizations failed, return initial parameter guesses
        return {
            'ϕ': 0.8,
            'F': np.exp(np.log(0.03)),
            'ν': 0.02,
            'ρ': 0.95,
            'c': 0.02,
            'x_init': initial_growth_observed,
            'v_init': 0.02,
            'initial_growth_observed': float(initial_growth_observed),
            'log_likelihood': -best_ll if best_ll < np.inf else np.nan,
            'success': False,
            'optimizer_message': 'Optimization failed',
        }
    
    # Extract optimized parameters
    phi_opt, log_F_opt, nu_opt, rho_opt, c_opt, x_init_opt, v_init_opt = best_result.x
    F_opt = np.exp(log_F_opt)
    
    return {
        'ϕ': float(phi_opt),
        'F': float(F_opt),
        'ν': float(nu_opt),
        'ρ': float(rho_opt),
        'c': float(c_opt),
        'x_init': float(x_init_opt),
        'v_init': float(v_init_opt),
        'initial_growth_observed': float(initial_growth_observed),
        'log_likelihood': float(-best_result.fun),
        'success': bool(best_result.success),
        'optimizer_message': str(best_result.message),
    }
