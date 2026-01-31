%nested objective: given beta, determine whether it is satisfy empirical moment inequalities 
%and return -sum(g_i^2), i = 1,..,p.
function [f] = luo_obj(beta,Z,moment_func,tau)
    n = size(Z,1); 
    % 1. build moment matrix G (n×m)
        for i = 1:n
            gi = moment_func(Z(i,:), beta);  % should return m×1
            if i==1
                m = numel(gi);
                G = zeros(n,m);
            end
            G(i,:) = gi(:)';
        end     
        
    % 2. compute column standard deviations
        mu = mean(G,1);
        s = sqrt(mean((G-mu).^2,1));
        s(s<eps) = 1; % avoid zeros
        
    % 3. check empirical moment inequalities 
%     A = zeros(m,1);v = sum(G,1)/n;
%     for j = 1:m
% 
%         A(j,1) = ((v(j)+tau*s(j))*(tau*s(j)-v(j))>0);
%     end
%     
%     if any(~A)
%         f = -10^8;
%     else
%         f = -sum(v.^2);
%     end
      v = sum(G,1)/n;
      if any(isnan(v))
          f = -1e10;
          return
      end
      
      viol = max(0, abs(v) - tau.*s);    % 1×m  
      kappa = log(m)/sqrt(n);                       % Penalty level
      f = -sum(v.^2) - kappa * sum(viol.^2); 

end