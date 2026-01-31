function [beta_hat] = Luo_preli_estimate(Z, moment_func, bounds, tau, m)
% Luo_preli_estimate  Compute Preliminary Step of GMM-Lasso of Luo et al
%
%  beta_hat, p_hat = Luo_preli_estimate(Z, moment_func, bounds, tau)
%
% Inputs:
%   Z           - n×? data matrix or cell array, each row is an observation Z_i
%   moment_func - function handle, g = moment_func(z, beta), returns an m×1 vector
%   bounds      - D×2 matrix of [lower_bound, upper_bound] for each parameter
%   tau         - relaxation constant (e.g. tau = 0.5*sqrt(log(m)/n))
%   m           - Number of mesh grids on each dimension of parameters
%
% Output:
%   beta_hat    - D×1 vector of estimated parameters
    
    % dimensions
    h = 1;
    D = size(bounds,1);  
    lb = bounds(:,1); ub = bounds(:,2);
    % Generate Grid
    if m==1
       grid = mean(bounds,2)';
       NGrid = 1;
    else
        vecs = cell(1,D);
        for d = 1:D
            vecs{d} = linspace(lb(d),ub(d),m);
        end
        [C{1:D}] = ndgrid(vecs{:});
        NGrid = numel(C{1});
        grid = zeros(NGrid,D);
        for d = 1:D
            grid(:,d) = C{d}(:);
        end
    end
      
    
    % build function evaluation 
    evals = zeros(NGrid,1);
    for i = 1:NGrid
        beta = grid(i,:);
        eval = luo_obj(beta,Z,moment_func,tau);
        evals(i) = eval;
    end
    
    % select optimized value
    valid_opt = ~isnan(evals);
    if ~any(valid_opt)
        beta_hat = nan(1,d);
        return;
    end
    
    evals_eff = evals;
    evals_eff(~valid_opt) = -inf;
    [~,idx] = max(evals_eff);
    beta_hat = grid(idx,:)';   
end