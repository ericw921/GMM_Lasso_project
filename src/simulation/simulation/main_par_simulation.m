% ============================================================================
% PARALLEL MONTE CARLO SIMULATION FOR MANY Moment ESTIMATION
% ============================================================================
%
% This script performs Monte Carlo simulations to evaluate the performance
% of Lasso-GMM estimator (Luo,2025), GMM-Shrinkage method (Liao,2013) 
% and Three-step moment selection(Shi, 2016), 
% for many moment problems.
% ============================================================================

clear;
clc;
tic_total=tic;

 % Initialization of Mark (2010)
addpath(genpath(pwd)) % Add all directories to the path
mexAll                % Compile mex files (not necessary on all systems

%  % Install CVX
cd cvx
cvx_setup
cd ..

% Initialize parallel pool
if isempty(gcp('nocreate'))
    c = parcluster('local');
    clust.NumWorkers=24;
    pool = parpool(c,24);
    fprintf('Parallel pool started with %d workers\n', c.NumWorkers);
else
    fprintf('Using existing parallel pool with %d workers\n', gcp().NumWorkers);
end

% Simulation Setting
rng(6);
M = 500; % number of simulation
%  simset = [80, 100,1];
%  simset = [80, 100,1;
%            120, 100,1;
%            150, 100,1;
%            80, 100, 2;
%            120, 100,2; %2 stands for 'cut_off'
%            150, 100,2];%1 stands for 'exponential_decay'
simset = [80, 100, 2;
            120, 100,2; %2 stands for 'cut_off'
            150, 100,2];%1 stands for 'exponential_decay'];
sim = size(simset,1);

for p = 1:sim
    % parameter
    n = simset(p,1);iv = simset(p,2); theta1 = 0.5; theta2 = 0.8;true_theta = [theta1;theta2];
    if simset(p,3)==1
        settings = 'exponential_decay';
    elseif simset(p,3)==2
        settings = 'cut_off';
    end
    omega = 2;
    
    % Pre-allocate result matrices
    A_theta_shi = zeros(2,M); 
    A_theta_liao = zeros(2,M);
    A_thetaL_luo = zeros(2,M);
    A_thetaPL_luo = zeros(2,M);
    momentselection_luo = cell(M,1);
    
    % Pre-allocate timing arrays
    time_liao_array = zeros(M,1);
    cpu_liao_array = zeros(M,1);
    time_shi_array = zeros(M,1);
    cpu_shi_array = zeros(M,1);
    time_luo_array = zeros(M,1);
    cpu_luo_array = zeros(M,1);
    
    %fprintf('Starting parallel Monte Carlo simulation (n=%d, M=%d)...\n', n, M);
    parallel_start_time = tic;
    
    parfor m = 1:M
        % Set different random seed for each worker to ensure reproducibility
        rng(6 + m);
        
        %% DGP
        [y,ex,w,z_1,z_2] = manyIV(n,iv,theta1,theta2,settings);
        
        %%  Liao 2013
        tic_liao = tic; cpu_start_liao = cputime;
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
        time_liao_array(m) = toc(tic_liao);
        cpu_liao_array(m) = cputime - cpu_start_liao;
        
        %% Shi 2016
        tic_shi = tic; cpu_start_shi = cputime;
        sample = [y,ex,w,z_1,z_2];
        %% REL
        % Define moment function
        moment_func = @objIVMoment;
        % Set parameter bounds for parameter
        bounds = [-5,5; %theta1 in [-5,5]
                  -5,5];%theta2 in [-5,5]   
        % compute tau
        mo =  size(w,2)+size(z_1,2)+size(z_2,2); %number of moments
        tau = 0.5* sqrt(log(mo)/n);
        
        % REL algorithm
        [theta_REL,p_REL] = REL_estimate(sample,moment_func,bounds,tau); 
        %%  Boosting-Type Greedy (BTG) Algorithm
        R = round((n/log(mo))^(1/5)); D = numel(theta_REL(:));
        moment_func2 = @obj2IVMoment;
        S = BTGA(sample,theta_REL,p_REL, moment_func2,R); 
        %% Bias-Correction
        theta_shi = BiasCorrection (sample,theta_REL,p_REL,moment_func2,S) ;
        A_theta_shi(:,m) = theta_shi;
        time_shi_array(m) = toc(tic_shi);
        cpu_shi_array(m) = cputime - cpu_start_shi;
        
        %% Luo 2025
        tic_luo = tic; cpu_start_luo = cputime;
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
        a = 0.05; t = 0.9*sqrt(n*log(2*mo/a))/n;
        option=optimset('TolCon',0.001,'TolFun',0.0001);
        [moments,gradm,sgradm] = unpackMoments(ini_theta_luo,sample,moment_func);
        c_moments = moments - kron(mean(moments),ones(n,1));
        vc = c_moments'*c_moments/n;
        [lambdaL,gamma] = mselection(moments,vc,gradm,sgradm,t);
        % LASSO estimation
        lassoobj = @(theta)lasso(lambdaL,theta,sample,moment_func);
        [theta_luo_L,j3] = fminunc(lassoobj,[0,1]',option);
        A_thetaL_luo(:,m) = theta_luo_L;
        % moment selection
        lambda_s = sum(transpose(lambdaL.^2));
        a = find(lambda_s); a1 = size(a,2);
        momentselection_luo{m,1} = a;
        % post-LASSO
        pgmmobj = @(theta)postlassogmm(theta,sample,a,vc,moment_func);
        [theta_luo_PL,j0] = fminunc(pgmmobj,[0,1]',option);
        A_thetaPL_luo(:,m) = theta_luo_PL;
        time_luo_array(m) = toc(tic_luo);
        cpu_luo_array(m) = cputime - cpu_start_luo;
    end
    
    parallel_elapsed_time = toc(parallel_start_time);
    fprintf('Parallel computation completed in: %.4f seconds\n', parallel_elapsed_time);
    % RMSE and Bias calculation
    bias_liao = mean(A_theta_liao, 2) - true_theta;
    rmse_liao = sqrt(mean((A_theta_liao - repmat(true_theta, 1, M)).^2, 2));

    bias_shi = mean(A_theta_shi, 2) - true_theta;
    rmse_shi = sqrt(mean((A_theta_shi - repmat(true_theta, 1, M)).^2, 2));

    bias_luo_L = mean(A_thetaL_luo, 2) - true_theta;
    rmse_luo_L = sqrt(mean((A_thetaL_luo - repmat(true_theta, 1, M)).^2, 2));

    bias_luo_PL = mean(A_thetaPL_luo, 2) - true_theta;
    rmse_luo_PL = sqrt(mean((A_thetaPL_luo - repmat(true_theta, 1, M)).^2, 2));
    % Size calculation
    true_theta = [0.5;0.8];
    for i = 1:2
        s_liao = A_theta_liao(i,:);s_shi = A_theta_shi(i,:);s_luo_L = A_thetaL_luo(i,:); s_luo_PL = A_thetaPL_luo(i,:);
        s1_liao = s_liao(:);s1_shi = s_shi(:);s1_luo_L = s_luo_L(:);s1_luo_PL = s_luo_PL(:);
        waldsize_liao(i,1) =1- ewaldsize(s1_liao,true_theta(i,1));
        waldsize_shi(i,1) =1- ewaldsize(s1_shi,true_theta(i,1));
        waldsize_luo_L(i,1) = 1-ewaldsize(s1_luo_L,true_theta(i,1));
        waldsize_luo_PL(i,1) = 1- ewaldsize(s1_luo_PL,true_theta(i,1));
    end    
    %moment coverage
    if  strcmp(settings,'cut_off')
        msr= 0;ms = 0;
        for j = 1:M
            ms = ms+length(momentselection_luo{j});
            if any(momentselection_luo{j}>iv+2)
                msr = msr+1;
            end
        end
        averagems = ms/M;
        averagemsr = 1 - msr/M;
    elseif strcmp(settings,'exponential_decay')
        ms = 0;
        for j = 1:M
            ms  = ms+length(momentselection_luo{j});
        end
        averagems = ms/M;   
    end
    
    % Calculate average times
    time_liao_elapsed = mean(time_liao_array);
    %cpu_elapsed_liao = mean(cpu_liao_array);
    time_shi_elapsed = mean(time_shi_array);
    %cpu_elapsed_shi = mean(cpu_shi_array);
    time_luo_elapsed = mean(time_luo_array);
    %cpu_elapsed_luo = mean(cpu_luo_array);
    
    % Save results
    filename = sprintf('par_simulation_outputn%d_IV%d_M%d_Options_%s.mat', n, iv, M, settings);
    save(filename,'bias_liao','rmse_liao','bias_shi','rmse_shi','bias_luo_L','rmse_luo_L','bias_luo_PL','rmse_luo_PL',...
        'waldsize_liao','waldsize_shi','waldsize_luo_L','waldsize_luo_PL','averagems','time_liao_elapsed','time_shi_elapsed',...
        'time_luo_elapsed');
    

end

elapsed_time = toc(tic_total); 
fprintf('Total execution time: %.4f seconds\n', elapsed_time);

% Performance report
fprintf('\n=== Performance Report ===\n');
fprintf('Liao method - Average time: %.4f sec', time_liao_elapsed)%, cpu_elapsed_liao);
fprintf('Shi method  - Average time: %.4f sec', time_shi_elapsed)%, cpu_elapsed_shi);
fprintf('Luo method  - Average time: %.4f sec', time_luo_elapsed)%, cpu_elapsed_luo);

fprintf('\n=== System Information ===\n');
fprintf('Computer: %s\n', computer);
fprintf('Number of cores: %d\n', feature('numcores'));
fprintf('Parallel workers: %d\n', gcp().NumWorkers);

% % Get CPU model name (cross-platform)
% if ispc
%     try
%         [~, cpu_raw] = system('wmic cpu get name /format:value | findstr "Name="');
%         cpu_lines = strsplit(strtrim(cpu_raw), '\n');
%         for i = 1:length(cpu_lines)
%             line = strtrim(cpu_lines{i});
%             if startsWith(line, 'Name=') && length(line) > 5
%                 cpu_name = strtrim(line(6:end)); % Remove 'Name=' prefix
%                 fprintf('CPU: %s\n', cpu_name);
%                 break;
%             end
%         end
%     catch
%         fprintf('CPU: Unable to retrieve CPU information\n');
%     end
% elseif ismac
%     try
%         [~, cpu_name] = system('sysctl -n machdep.cpu.brand_string');
%         fprintf('CPU: %s\n', strtrim(cpu_name));
%     catch
%         fprintf('CPU: Unable to retrieve CPU information\n');
%     end
% elseif isunix
%     try
%         [~, cpu_name] = system('cat /proc/cpuinfo | grep "model name" | head -1 | cut -d: -f2');
%         fprintf('CPU: %s\n', strtrim(cpu_name));
%     catch
%         fprintf('CPU: Unable to retrieve CPU information\n');
%     end
% end
% 
% fprintf('Architecture: %s\n', computer);
% fprintf('MATLAB version: %s\n', version);

%Close parallel pool to free resources
delete(pool);
exit;
fprintf('Parallel pool closed\n');
