function [beta_hat,p_hat] = REL_estimate(Z, moment_func, bounds, tau)
% REL_estimate  Compute Relaxed Empirical Likelihood estimator
%
%  beta_hat = REL_estimate(Z, moment_func, bounds, tau)
%
% Inputs:
%   Z           - n×? data matrix or cell array, each row is an observation Z_i
%   moment_func - function handle, g = moment_func(z, beta), returns an m×1 vector
%   bounds      - D×2 matrix of [lower_bound, upper_bound] for each parameter
%   tau         - relaxation constant (e.g. tau = 0.5*sqrt(log(m)/n))
%
% Output:
%   beta_hat    - D×1 vector of estimated parameters
%   p_hat       - N×1 vector of estimated probabilities
    global REL_p
    REL_p = [];

    % convergence tolerance for outer loop
    eps_beta = 1e-6;    
    % lower bound for p_i to avoid log(0)
    delta = 1e-8;      

    % dimensions
    
    D = size(bounds,1);

    % initial guess: midpoints of bounds
    beta0 = mean(bounds,2);

    % set fmincon options, use interior-point algorithm
    lb = bounds(:,1);
    ub = bounds(:,2);
    options = optimoptions('fminunc', ...
               'Algorithm','quasi-newton', ...
               'Display','off', ...
               'Useparallel',false,...
               'TolX',eps_beta, ...
               'TolFun',eps_beta, ...
               'MaxIter',500);
    obj_func = @(beta) inner_obj(beta, Z, moment_func, tau, delta);

    % minimize negative log-likelihood via fmincon
%     beta_hat = fmincon(obj_func, beta0, ...
%                        [],[],[],[], lb, ub, [], options);
      beta_hat = fminunc(obj_func, beta0,options);
      p_hat = REL_p;
    clear global REL_p;

end
