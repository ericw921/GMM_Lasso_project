function [y, x, w, z_valid, z_potential] = manyIV(n, m, theta_1, theta_2, mode)
% MANYIV Generate data for linear regression with many instrumental variables
%
% This function implements a Data Generating Process (DGP) for studying
% many instrumental variables estimation problems in econometrics.
%
% INPUTS:
%   n        - Sample size (scalar)
%   m        - Total number of instrumental variables (scalar)
%   theta_1  - Coefficient on endogenous variable x in structural equation (scalar)
%   theta_2  - Coefficient on exogenous variable w in structural equation (scalar)
%   mode     - String specifying Pi parameter setting:
%              'exponential_decay': Pi decays exponentially
%              'cut_off': Pi has finite support (first k elements are non-zero)
%
% OUTPUTS:
%   y           - Dependent variable (n x 1)
%   x           - Endogenous variable (n x 1)
%   w           - Exogenous variable (n x 1)
%   z_valid     - Known valid IV z_1 (n x 1)
%   z_potential - Potential IVs Z = [z_2, ..., z_m] (n x (m-1))
%
% MODEL SPECIFICATION:
%   Structural equation: y = theta_1 * x + theta_2 * w + eps
%   First stage equation: x = alpha_1 * z_1 + alpha_2 * w + Z * Pi + u
%   where Z = [z_2, ..., z_m] are potential instruments with varying strength

  % ==================== DGP PARAMETER SETTINGS ====================
  % Fixed parameters following econometric literature on many IV problems
  C = 10;                      % Scaling constant for Pi vector (instrument strength)
  sigma_z = 1;                % Standard deviation of instrumental variables
  alpha_1 = C;                % First stage coefficient on valid IV z_1 (strong instrument)
  alpha_2 = 0.5;              % First stage coefficient on exogenous variable w
  k = 10;                     % Number of effective IVs among potential IVs
  
  % Error term covariance matrix - creates endogeneity problem
  % Corr(eps, u) = 0.6 ensures x is endogenous in structural equation
  Sigma_eps_u = [1, 0.6; 0.6, 1];
  
  % ==================== GENERATE EXOGENOUS VARIABLE ====================
  % Generate exogenous variable w ~ N(0,1)
  w = randn(n, 1);
  
  % ==================== CONSTRUCT IV CORRELATION STRUCTURE ====================
  % Generate IV correlation matrix with AR(1) structure
  % Corr(z_i, z_j) = 0.5^|i-j| creates realistic dependence among instruments
  rho_matrix = zeros(m, m);
 if strcmp(mode, 'exponential_decay') 
  for i = 1:m
      for j = 1:m
          rho_matrix(i, j) = 0.5^abs(i - j);
      end
  end
 elseif strcmp(mode,'cut_off')
     [L1,J1] = meshgrid(1:k+1,1:k+1);
     rho_matrix(1:k+1,1:k+1) = 0.5.^abs(L1-J1);
     [L2,J2] = meshgrid(k+2:m,k+2:m);
     rho_matrix(k+2:m,k+2:m) = 0.5.^abs(L2-J2);
 end
  
  % Convert correlation to covariance matrix
  Sigma_z = sigma_z * rho_matrix;
  
  % ==================== GENERATE CORRELATED INSTRUMENTAL VARIABLES ====================
  % Generate all IVs from multivariate normal distribution
  % Use Cholesky decomposition for computational efficiency
  try
      L = chol(Sigma_z, 'lower');
      z_all = randn(n, m) * L';
  catch
      % Fallback if Cholesky fails (matrix not positive definite)
      warning('Cholesky decomposition failed, using eigenvalue decomposition');
      [V, D] = eig(Sigma_z);
      D(D < 0) = 1e-10; % Ensure positive eigenvalues for numerical stability
      L = V * sqrt(D);
      z_all = randn(n, m) * L';
  end
  
  % ==================== SEPARATE VALID AND POTENTIAL INSTRUMENTS ====================
  z_valid = z_all(:, 1);           % z_1: known valid IV (always strong)
  z_potential = z_all(:, 2:end);   % Z: potential IVs [z_2, ..., z_m] (varying strength)
  
  % ==================== SET FIRST STAGE COEFFICIENTS (Pi) ====================
  % Pi vector determines the strength of potential instruments in first stage
  if strcmp(mode, 'exponential_decay')
      % Mode 1: Pi decays exponentially - creates gradually weakening instruments
      % Pi = C * (1, 0.5, 0.5^2, ..., 0.5^(m-2)) for z_2 to z_m
      Pi = C * (0.5).^(0:(m-2));  % Exponential decay pattern
      
  elseif strcmp(mode, 'cut_off')
      % Mode 2: Pi has finite support - only first k instruments are relevant
      % This creates a sparse structure where most instruments are irrelevant
      
      Pi = zeros(1, m-1);
      Pi(1:min(k, m)) = C;  % Only first k potential IVs have non-zero coefficients
      
  else
      error('Mode must be either ''exponential_decay'' or ''cut_off''');
  end
  
  % ==================== GENERATE JOINT ERROR TERMS ====================
  % Generate correlated error terms for structural and first stage equations
  errors = mvnrnd([0, 0], Sigma_eps_u, n);
  eps = errors(:, 1);  % Structural equation error term
  u = errors(:, 2);    % First stage equation error term
  
  % ==================== GENERATE ENDOGENOUS VARIABLE ====================
  % First stage equation: x = alpha_1 * z_1 + alpha_2 * w + Z * Pi' + u
  % This creates endogeneity through correlation between u and eps
  x = alpha_1 * z_valid + alpha_2 * w + z_potential * Pi' + u;
  
  % ==================== GENERATE DEPENDENT VARIABLE ====================
  % Structural equation: y = theta_1 * x + theta_2 * w + eps
  % x is endogenous due to Corr(u, eps) ≠ 0
  y = theta_1 * x + theta_2 * w + eps;
  
end
