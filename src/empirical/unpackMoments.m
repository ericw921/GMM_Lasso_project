function [moment_contribs, avg_grad, grad_contribs] = unpackMoments(theta, x, objfun)
%
% Treats a moment function 'objfun' as a black box and calls it iteratively
% for each sample (observation) to compute the per-sample contributions of
% the moment conditions and their gradients.
%
% INPUTS
% theta:  A p x 1 column vector of model parameters to be estimated.
% x:      An N x k data matrix, where N is the total number of samples.
% objfun: A function handle (e.g., @objIVMoment). This function must be
%         able to process a single row of data x_i (a 1 x k vector for
%         the ith sample) and return the corresponding aggregated moments
%         g (M x 1) and the gradient im_grad (M x p).
%
% OUTPUTS
% moment_contribs: An N x M matrix of the moment condition contributions
%                  for all sample.
% avg_grad:        An M x p matrix of the average gradient of the moment
%                  conditions across all samples.
% grad_contribs:   An N x M x p array of the moment condition gradients
%                  for each sample.

% Initialization
[N, ~] = size(x); % N is the number of samples
p = length(theta);

[g_sample, grad_sample] = objfun(x(1,:),theta);
M = size(g_sample, 1); grad_contribs = zeros(N, M, p);moment_contribs = zeros(N, M);
if size(grad_sample, 2) ~= p
        error('The number of parameters (p) does not match the gradient dimension from objfun.');
end

 for i = 1:N
        % Extract the data row for the current sample i
        x_i = x(i, :);
        [g_i, grad_i] = objfun(x_i,theta);
        moment_contribs(i, :) = g_i(:)';  
        grad_contribs(i, :, :) = grad_i; 
 end
 avg_grad = squeeze(sum(grad_contribs, 1)) / N;
 if p==1
     avg_grad = avg_grad(:);
 end

end

