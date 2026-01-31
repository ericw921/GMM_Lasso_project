function [beta_hat, se_robust, t_stat] = poisson_ml(y, x)
% EST_POISSON_ML Performs Poisson Quasi-Maximum Likelihood Estimation (QMLE)
%
% Inputs:
%   y - Dependent variable (N x 1 count data)
%   x - Regressor matrix (N x K), must include a column of ones for the intercept
%
% Outputs:
%   beta_hat      - Estimated coefficients
%   se_robust     - Robust standard errors (Sandwich Estimator)
%   t_stat        - t-statistics
%   results_table - A MATLAB Table containing the estimation results
%
% Methodology:
%   Optimizes the Poisson log-likelihood using the BFGS Quasi-Newton algorithm
%   with analytic gradients and numerical overflow protection.

    %% 1. Data Dimension Check
    [N, K] = size(x);
    if size(y, 1) ~= N
        error('Error: Y and X must have the same number of observations.');
    end

    %% 2. Obtain High-Quality Initial Values
    % Use OLS estimates of log(y + delta) as starting values. 
    % This prevents slow convergence or stalling associated with starting at zero.
    % Reference: Cameron & Trivedi (2010).
    delta = 0.1;
    y_log = log(y + delta);
    beta_init = (x' * x) \ (x' * y_log);

    %% 3. Optimization Options Configuration
    % Utilize the Quasi-Newton (BFGS) algorithm and specify analytic gradients 
    % ('SpecifyObjectiveGradient'). This enables the solver's advanced line-search 
    % mechanisms to handle potential numerical instability (overflow).
    options = optimoptions('fminunc', ...
        'Algorithm', 'quasi-newton', ...
        'SpecifyObjectiveGradient', true, ...
        'Display', 'off', ...          % Set to 'iter' to view optimization progress
        'MaxFunctionEvaluations', 10000, ...
        'OptimalityTolerance', 1e-6);

    %% 4. Execute Optimization (fminunc)
    % Define anonymous function handle, fixing data inputs y and x
    obj_fun = @(b) poisson_nll_gradient(b, y, x);
    
    [beta_hat, ~, exitflag] = fminunc(obj_fun, beta_init, options);

    if exitflag <= 0
        warning('Poisson ML convergence not achieved.');
    end

    %% 5. Post-Estimation: Standard Error Calculation
    % Compute the final conditional means
    eta = x * beta_hat;
    mu = exp(eta);
    
    % A. Compute the Hessian Matrix (The "Bread")
    % H = X' * W * X, where W = diag(mu)
    % Vectorized implementation for efficiency:
    H = x' * (mu .* x); 
    
    % B. Compute the Outer Product of Gradients (The "Meat")
    % This component is required for robust (sandwich) standard errors.
    % Score_i = (y_i - mu_i) * x_i
    residuals = y - mu;
    scores = residuals .* x; % N x K matrix
    B = scores' * scores;    % K x K matrix
    
    % C. Compute Robust Variance-Covariance Matrix (Sandwich Estimator)
    % V_robust = H^-1 * B * H^-1
    % This provides consistent SEs even if the Poisson distribution is misspecified 
    % (e.g., in the presence of overdispersion), assuming the mean is correctly specified.
    H_inv = inv(H);
    V_robust = H_inv * B * H_inv;
    
    % D. Extract Standard Errors
    se_robust = sqrt(diag(V_robust));
    
    % Compute t-statistics
    t_stat = beta_hat ./ se_robust;

    %% 6. Generate Results Table
%     results_table = table(beta_hat, se_robust, t_stat, ...
%         'VariableNames', {'Coef', 'Robust_SE', 't_stat'});

end

%% --- Auxiliary Function: Negative Log-Likelihood & Gradient ---
function [f, g] = poisson_nll_gradient(beta, y, x)
    % Compute linear predictor
    eta = x * beta;
    
    % --- Core Defense: Prevent Numerical Overflow of mu ---
    % Check if the exponential function is approaching the floating-point limit.
    % exp(709) exceeds realmax. If overflow is detected, return a large 
    % penalty value to force the optimizer to perform step backtracking.
    if max(eta) > 700
        f = 1e20 + sum(eta(eta>700).^2); % Penalized objective function
        g = zeros(size(beta));           % Gradient set to zero/dummy value
        return;
    end
    
    mu = exp(eta);
    
    % Compute Negative Log-Likelihood (NLL)
    % Likelihood L = sum( y*x'b - exp(x'b) ) -> NLL = -L
    % Note: Constant terms involving y! are omitted as they do not affect optimization.
    f = -sum(y .* eta - mu);
    
    % Compute Analytic Gradient
    % dL/db = X'(y - mu) -> d(NLL)/db = -X'(y - mu)
    if nargout > 1
        g = -x' * (y - mu);
    end
end