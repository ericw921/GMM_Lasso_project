function [g,im_grad] = objIVMoment(x,beta1) % additive moments in poisson, see Windmeijer(2006)
y = x(:,1);w = x(:,2:6);z = x(:,7:end);IV = z;beta = beta1(:);
mu = exp(w*beta);
% if any(isinf(mu))
%     g = inf;
%     im_grad = zeros(size(IV,2),size(w,2));
%     return;
% end
g = IV'*(y-safe_exp(w*beta));
im_grad = IV'*((-w).*safe_exp(w*beta));

% im_grad = IV'*((-w).*mu);
% g = IV'*(y-mu);
end

function mu = safe_exp(x)
max_val = 4; 
 xb_clipped = min(x,max_val);
 xb_clipped = max(xb_clipped,-max_val);
 mu = exp(xb_clipped);
end