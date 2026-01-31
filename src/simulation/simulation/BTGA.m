function s = BTGA(z,beta,p,moment_func,R)
    n = size(z,1);D = numel(beta(:)); s = [];
    % build moment matrix g and sample mean of grad under implied prob
    for i = 1:n
        [gi,Gi] = moment_func(z(i,:),p(i),beta); % return m×1 and m×D
        if i==1
            m = numel(gi);
            g = zeros(n,m);
            G = zeros(n,m,D);
        end
        g(i,:) = gi(:)'; % n×m matrix of sample moment
        G(i,:,:) = Gi;
    end
    G_hat = squeeze(sum(G,1)); % m×D matrix of grad
    mu = mean(g,1);
    V = (g - mu)'*(g - mu)/n;
    
    %Boosting-type greedy algorithm
    [m,~] = size(G_hat); set = cell(1,D);
    for d = 1:D
        A = [];B = 1:m; r = 1;
        while r<=R
            dic = zeros(numel(B),2);
                  h = 1;
            for j = B
                idx_temp = [A,j];
                V_temp = V(idx_temp, idx_temp);
                G_temp = G_hat(idx_temp,:);
                Fisher = G_temp'*pinv(V_temp)*G_temp;
                dic(h,1)= Fisher(d,d);
                dic(h,2)= j;
                h = h+1;
            end
            [~, idx] = max(dic(:,1));
            best_f = dic(idx,2);
            A = [A,best_f];
            B(B == best_f) = [];
            r = r+1;
        end
        set{d} = A;
    end
    for i = 1:D
        s = union(s,set{i});   
    end
    
end