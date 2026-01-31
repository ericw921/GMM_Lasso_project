function [theta_hat, beta_hat, selected_moments] = adaptive_gmm_shrinkage(g_q_func,g_k_func,...
    theta_init,beta_init,n,omega,weight)
% ADAPTIVE_GMM_SHRINKAGE in Liao (2013) - Moment selection via adaptive Lasso penalty，
%   Specifically, we solve the Adaptive Lasso penalized GMM：
%   min [g_q_func(theta)', g_k_func(theta)'-beta_init'] W [g_q_func(theta); g_k_func(theta)-beta_init] + n sum_k lambda*omega*|theta_k| 
%   
% Inputs:
%   g_q_func: trusted moments function handle that returns function and gradient given
%             parameter theta: @(theta) -> q x 1 and q x p
%   g_k_func: candidate moments function handle that returns function and gradient given
%             parameter theta: @(theta) -> k x 1 and k x p  
%   theta_init: initial theta estimation (p x 1 vector)
%   beta_init: initial beta estimation (k x 1 vector)
%   options: struct with lambda, omega, max_iter, tol, threshold fields
%   weight: weighting matrix of GMM estimation [(q+k) x (q+k) matrix]
%
% Outputs:
%   theta_hat: estimated parameters (p x 1)
%   beta_hat: moment selection coefficients (k x 1, ≈0 means selected)
%   selected_moments: indices of selected candidate moments

% step 1. Initialize parameters
  p3 = size(theta_init,1); %p
  p2 = size(beta_init,1); %k
  p1 = size(weight,1)-p2 ; %q
% Compute adaptive weights
  w = abs(beta_init').^(-omega);
  w_Liao = [zeros(1,p3),w]';
  lambda_Liao = 2*n*sqrt(log(p2))*n^(-1/2-omega/4);
  w_schmidt = w_Liao.*lambda_Liao;
  
% Reparametrize
  funObj = @(ttt)repa_gmmobj(ttt,g_q_func, g_k_func, weight, p1,p2,p3,n);
  
% L1 penalized gmm
  x0 = [theta_init(:);beta_init(:)];
  para_hat = L1General2_PSSgb(funObj,x0,w_schmidt);
  
  
 % Extract results
   theta_hat = para_hat(1:p3);
   beta_hat = para_hat(p3+1:end);
   selected_moments = find(abs(beta_hat)==0);

end