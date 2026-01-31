 % nested objective: given beta, solve for p and return -sum(log(p))
    function f = inner_obj(beta,Z,moment_func,tau,delta)
        global REL_p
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

        % 2. compute column standard deviations and normalize
        mu = mean(G,1);                
        s  = sqrt(mean((G - mu).^2,1))';  
        s(s<eps) = 1;  % avoid zeros

        % 3. assemble linear constraints A*p <= b
        A = zeros(2*m, n);
        for j = 1:m
            v = G(:,j) / s(j);  
            A(j,    :) =  v';
            A(m+j,  :) = -v';
        end
        b = tau * ones(2*m,1);

        % 4. solve max sum(log(p)) subject to simplex and A*p<=b
        cvx_begin quiet
            variable p(n)
            maximize( sum(log(p)) )
            subject to
                sum(p) == 1;
                p >= delta;
                A * p <= b;
        cvx_end
        
        status_struct.cvx_status = cvx_status;
        
        success = ["Solved","Inaccurate/Solved"];
        status_struct.success = ismember(cvx_status,success);
        
       % 5. return negative log-likelihood for fmincon
        
        if ~status_struct.success
            
            % if feasible set is null, give a large negative value
            p_fullback = zeros(n);
            p_fullback(1:n-1) = delta;
            p_fullback(n) = 1-n*delta;
            f = -sum(log(p_fullback));
        else
            f = - sum(log(p));
        end
        
        REL_p = p;

       

        
    end