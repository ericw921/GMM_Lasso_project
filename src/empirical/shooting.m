function [lambda] = shooting(omega,grad,t, gamma,n,MaxIter,OptTolNorm)
% This function is calculate:
% solution to the Lasso estimation
% based on "selecting informative moment via Lasso" 
% utilizing Shooting algorithm 
%
%INPUT
%omega: A m*m matrix of sample average variance-covariance matrix of moments
%grad: A m*d matrix of sample average moments gradient
%t: uniform penaly
%gamma: a m*d vector of moment-specific Refined empirical penalty
%n: number of sample
%MaxIter: maximum number of iteration
%OptTolNorm: convergence tolerance level
%lambda: A m*d initial guess of lambda
%
%OUTPUT
%lambda:A m*d moment selection vector
[m] = size(omega,1);[d] = size(grad,2);

%% data standarization
%grad1 = grad; 
% grad = grad - kron(mean(grad),ones(m,1));
% %omega = (omega - kron((mean(omega)),ones(m,1)))./kron(sqrt((var(omega))),ones(m,1));
% omega = normalize(omega);

% %Initial guess: OLS
% lambda_ini = omega\grad;
lambda_ini = pinv(omega)*grad;
%Initial guess: Ridge estimation

%   gammar = sqrt(max(var(omega)))*log(n);
%   tuning = 0.001*gammar;%%
%   lambda_ini = inv(omega+tuning*eye(m))*grad;%starting point of lambda


  
lambdanew = zeros(m,1);
lambdaold = zeros(m,1);
omega_diag = diag(omega);
for i = 1:d
    Iter = 0;
    lambdanew = lambda_ini(:,i);

    while Iter<MaxIter
        
        lambdaold = lambdanew;
        for j =1:m
%             jminus = setdiff(1:m,j);
%             s0 = omega(j,jminus)*lambdanew(jminus,1)- grad(j,i);
            omega_lambda_j = omega(j,:)*lambdanew;
            s0 = omega_lambda_j - omega_diag(j)*lambdanew(j) - grad(j,i);
            tuning = t*gamma(j,i);  %%
            if s0>tuning
                lambdanew(j,1) = (tuning-s0)/omega(j,j);
            elseif s0<(-1)*tuning
                lambdanew(j,1) = ((-1)*tuning-s0)/omega(j,j);
            else
                lambdanew(j,1) = 0;
            end
        end
          %tol = norm(lambdanew-lambdaold,1);
          tol = norm(lambdanew-lambdaold,inf);
            if tol<OptTolNorm
                break
            end
%             lambdaold = lambdanew;
            Iter = Iter+1;
    end
     lambda(:,i)=lambdanew;
     if (Iter<MaxIter)
       fprintf( 'shooting: Number of iteration reached: %d \n',Iter ); 
     elseif (Iter >= MaxIter)
        fprintf( 'Maximum number of iteration reached, shooting may not converge.');
        fprintf('shooting:Convergence Level: %d \n',tol);
        fprintf('shooting:Number of parameters: %d \n',i);
     end
  
end
end

