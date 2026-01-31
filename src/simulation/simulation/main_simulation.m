% ============================================================================
% MONTE CARLO SIMULATION FOR MANY Moment ESTIMATION
% ============================================================================
%
% This script performs Monte Carlo simulations to evaluate the performance
% of Lasso-GMM estimator （Luo,2025), GMM-Shrinkage method (Liao,2013) 
%and Three-step moment selection(Shi, 2016), 
%for many moment problems.
% ============================================================================

clear;
clc;
tic;
%Initialization of Mark (2010)
addpath(genpath(pwd)) % Add all directories to the path
mexAll                % Compile mex files (not necessary on all systems

%Install CVX
cd cvx
cvx_setup
cd ..

%Simulation Setting
rng(6);
M = 5; % number of simulation
simset = [80, 100;
          120, 100;
          150, 100 ];
sim = size(simset,1);
time_liao_elapsed = 0; cpu_elapsed_liao = 0;
time_shi_elapsed = 0; cpu_elapsed_shi = 0;
time_luo_elapsed = 0; cpu_elapsed_luo = 0;

for p = 1:sim
    % parameter
    n = simset(p,1);iv = simset(p,2); theta1 = 0.5; theta2 = 0.8;true_theta = [theta1;theta2];
    omega = 2;
    A_theta_shi = zeros(2,M); 
    A_theta_liao = zeros(2,M);
    A_thetaL_luo = zeros(2,M);
    A_thetaPL_luo = zeros(2,M);
    momentselection_luo = cell(M,1);
    
    for m = 1:M
        %% DGP
        [y,ex,w,z_1,z_2] = manyIV(n,iv,theta1,theta2,'exponential_decay');
        %%  Liao 2013
        tic; cpu_start_liao = cputime;
        % Initial Estimation
        z_ini = [w , z_1]; %Valid IV (n x 2) 
        weight1 = ones(size(z_ini,2),1);
        EW = diag(weight1);W1 = EW;
        x = [ex, w]; % Regressors (n x 2)
        Yz_ini = z_ini'*y; Xz_ini = z_ini'*x;
        theta_ini = (Xz_ini'*W1*Xz_ini)\(Xz_ini'*W1*Yz_ini);  
        Yz_potential = z_2'*y; Xz_potential = z_2'*x;
        beta_ini = (Yz_potential-Xz_potential*theta_ini)/n;
        
        % GMM-shrinkage method and Post-shrinkage GMM(PS-GMM)
        z = [w,z_1,z_2]; weight2 = ones(size(z,2),1);EW2 = diag(weight2);W2 = EW2;
        % Define function handles g_q and g_k
        z_q = z_ini; z_k = z_2;
        Yz_q = z_q'*y; Xz_q = z_q'*x;Yz_k = z_k'*y; Xz_k = z_k'*x;
        g_q = @(tt) objIVMoment1(tt,Yz_q ,Xz_q ,n);
        g_k = @(tt) objIVMoment1(tt,Yz_k,Xz_k, n);
        % GMM-Shrinkage
        [theta_liao,beta_liao, selected_moment_liao] = adaptive_gmm_shrinkage(g_q,g_k,...
    theta_ini,beta_ini,n,omega,W2);
       A_theta_liao(:,m) = theta_liao;
        time_liao_single = toc; 
        time_liao_elapsed = time_liao_single+time_liao_elapsed;
        cpu_elapsed_liao = cputime - cpu_start_liao+cpu_elapsed_liao;
        
        %% Shi 2016
        tic;cpu_start_shi = cputime;
        sample = [y,ex,w,z_1,z_2];
              %% REL
        %Define moment function
        moment_func = @objIVMoment;
        % Set parameter bounds for parameter
        bounds = [-5,5; %theta1 in [-5,5]
                  -5,5];%theta2 in [-5,5]   
        % compute tau
        mo =  size(w,2)+size(z_1,2)+size(z_2,2); %number of moments
        tau = 0.5* sqrt(log(mo)/n);
        
        %REL algorithm
        [theta_REL,p_REL] = REL_estimate(sample,moment_func,bounds,tau); 
              %%  Boosting-Type Greedy (BTG) Algorithm
       R = round((n/log(mo))^(1/5)); D = numel(theta_REL(:));
       moment_func2 = @obj2IVMoment;
       S = BTGA(sample,theta_REL,p_REL, moment_func2,R); 
              %% Bias-Correction

        theta_shi = BiasCorrection (sample,theta_REL,p_REL,moment_func2,S) ;
        A_theta_shi(:,m) = theta_shi;
       time_shi_single = toc;
       time_shi_elapsed = time_shi_elapsed + time_shi_single;
        cpu_elapsed_shi = cputime - cpu_start_shi+cpu_elapsed_shi;
        
        %% Luo 2025
        tic;cpu_start_luo = cputime;
        sample = [y,ex,w,z_1,z_2];
              %% Initial Estimation
        % Define moment functions
        moment_func = @objIVMoment;
        % Set parameter bounds for parameter
        bounds = [-5,5; %theta1 in [-5,5]
                  -5,5];%theta2 in [-5,5]
        % Determine Grid No.
        mesh = 100;
        % compute tau2
        mo = size(w,2)+size(z_1,2)+size(z_2,2); %number of moments
        c = 1.5; gamma = 1/log(n^2);
        tau2 = 2.5*sqrt(log(c*mo/gamma)/n);
        % Initial Estimation
        [ini_theta_luo] = Luo_preli_estimate(sample,moment_func,bounds,tau2,mesh);
        
              %% LASSO and post-LASSO estimator      
        a = 0.05; t = 1.01*sqrt(n*log(2*mo/a))/n;
        option=optimset('TolCon',0.001,'TolFun',0.0001);
        [moments,gradm,sgradm] = unpackMoments(ini_theta_luo,sample,moment_func);
        c_moments = moments - kron(mean(moments),ones(n,1));
        vc = c_moments'*c_moments/n;
        [lambdaL,gamma] = mselection(moments,vc,gradm,sgradm,t);
        %LASSO estimation
        lassoobj = @(theta)lasso(lambdaL,theta,sample,moment_func);
        [theta_luo_L,j3] = fminunc(lassoobj,[0,1]',option);
        A_thetaL_luo(:,m) = theta_luo_L;
        %moment selection
        lambda_s = sum(transpose(lambdaL.^2));
        a = find(lambda_s); a1 = size(a,2);
        momentselection_luo{m,1} = a;
        %post-LASSO
        pgmmobj = @(theta)postlassogmm(theta,sample,a,vc,moment_func);
        [theta_luo_PL,j0] = fminunc(pgmmobj,[0,1]',option);
        A_thetaPL_luo(:,m) = theta_luo_PL;
        time_luo_single = toc;
        time_luo_elapsed = time_luo_single+time_luo_elapsed;
        cpu_elapsed_luo = cputime - cpu_start_luo+cpu_elapsed_luo;
        
    end
    % RMSE and Bias calculation
    bias_liao = mean(A_theta_liao, 2) - true_theta;
    rmse_liao = sqrt(mean((A_theta_liao - repmat(true_theta, 1, M)).^2, 2));

    bias_shi = mean(A_theta_shi, 2) - true_theta;
    rmse_shi = sqrt(mean((A_theta_shi - repmat(true_theta, 1, M)).^2, 2));

    bias_luo_L = mean(A_thetaL_luo, 2) - true_theta;
    rmse_luo_L = sqrt(mean((A_thetaL_luo - repmat(true_theta, 1, M)).^2, 2));

    bias_luo_PL = mean(A_thetaPL_luo, 2) - true_theta;
    rmse_luo_PL = sqrt(mean((A_thetaPL_luo - repmat(true_theta, 1, M)).^2, 2));
    
    %running time average
    time_liao_elapsed = time_liao_elapsed/M; cpu_elapsed_liao=cpu_elapsed_liao/M;
    time_shi_elapsed = time_shi_elapsed/M; cpu_elapsed_shi = cpu_elapsed_shi/M;
    time_luo_elapsed = time_luo_elapsed/M; cpu_elapsed_luo = cpu_elapsed_luo/M;

    filename = sprintf('simulation_outputn%d_iv%d_M%d.mat', n, iv, M);


    save(filename);
    
end
elapsed_time = toc; 
fprintf('Execution Time: %.4f seconds\n', elapsed_time);


fprintf('=== System Information ===\n');
fprintf('Computer: %s\n', computer);
fprintf('Number of cores: %d\n', feature('numcores'));
% Get CPU model name only
[~, cpu_raw] = system('wmic cpu get name /format:value | findstr "Name="');
cpu_lines = strsplit(strtrim(cpu_raw), '\n');
for i = 1:length(cpu_lines)
    line = strtrim(cpu_lines{i});
    if startsWith(line, 'Name=') && length(line) > 5
        cpu_name = strtrim(line(6:end)); % Remove 'Name=' prefix
        fprintf('CPU: %s\n', cpu_name);
        break;
    end
end
fprintf('Cores: %d\n', feature('numcores'));
fprintf('Architecture: %s\n', computer);
fprintf('MATLAB version: %s\n', version);



