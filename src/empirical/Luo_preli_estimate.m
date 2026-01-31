function [beta_hat] = Luo_preli_estimate(Z, moment_func, bounds, tau, m,option)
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
%   option      - if option = 1, Vanilla Grid Search
%                 if option = 2, Particle Swarm Optimization + Nelder-Mead 
%
% Output:
%   beta_hat    - D×1 vector of estimated parameters
    
    if nargin < 6 || isempty(option)
        option = 1;
    end

    % dimensions
    h = 1;
    D = size(bounds,1);  
    lb = bounds(:,1); ub = bounds(:,2);
    if option ==1 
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
        valid_opt = ~(evals==-10^8);
        if ~any(valid_opt)
            beta_hat = nan(1,D);
            return;
        end

        evals_eff = evals;
        evals_eff(~valid_opt) = -inf;
        [~,idx] = max(evals_eff);
        beta_hat = grid(idx,:)'; 
    elseif option==2
%         x_hat = [ -11.86,.59,.31, .33, -.002,.02,.21,.24];%select initial particle
%         swarmsize = 50+D*10;
%         X0 = ones(swarmsize,D).*lb' + rand(swarmsize,D).*(ub'-lb'); 
%         k=20;
%         sigma = 0.05*(ub-lb); 
%         X0(1:k,:) = x_hat + randn(k,D).*sigma';
%         X0 = min(max(X0, lb'), ub');
%         pso_opts = optimoptions('particleswarm','SwarmSize',swarmsize,'MaxIterations', 300 , ...
%             'InitialSwarmMatrix', X0,...
%             'Display', 'iter');
        pso_opts = optimoptions('particleswarm','SwarmSize',50+D*10,'MaxIterations', 300 , ...
           'Display', 'iter');
        fun = @(beta)-luo_obj(beta,Z,moment_func,tau);
        [beta_hat_pso,fvar,~] = particleswarm(fun,D,lb,ub,pso_opts);
        if fvar>5*10^7
            beta_hat = nan(1,D);
            return;
        end
        
        fmincon_opts = optimoptions('fmincon', 'Algorithm', 'interior-point', 'Display', 'iter', ...
                       'SpecifyObjectiveGradient', false, 'MaxIterations', 500);
        beta_hat = fmincon(fun,beta_hat_pso,[],[],[],[],lb,ub,[],fmincon_opts);
    end
end