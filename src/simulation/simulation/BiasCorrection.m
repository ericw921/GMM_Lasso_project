function y = BiasCorrection (sample,theta_REL,p_REL,moment_func,S) 
      n = size(sample,1);D = numel(theta_REL(:));
      for i =1:n
           [gi,Gi] = moment_func(sample(i,:),p_REL(i),theta_REL);
           if i==1
               m = numel(gi);
               g = zeros(n,m);
               G = zeros(n,m,D);
           end
           g(i,:) = gi(:)';
           G(i,:,:) = Gi;
       end
       G_hat = squeeze(sum(G,1));
       mu = mean(g,1);
       V_hat = (g - mu)'*(g - mu)/n;
       
       G_hat_S = G_hat(S,:); V_hat_S = V_hat(S,S);W_hat_S = pinv(V_hat_S);
       g_hat_S = g(:,S)'*p_REL;
       Phi_hat = G_hat_S'*W_hat_S*G_hat_S;
       B_hat =  pinv(Phi_hat)*G_hat_S'*W_hat_S*g_hat_S;
       y = theta_REL - B_hat ;
end
