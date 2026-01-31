function [lambda_out,gamma_out]= mselection (g,omega, grad,sgrad,t)
%[[lambdaz,s,gamma]= mselection [g,Omega, grad,sg,sgrad]
% This function calculate:
% moment selection vector and Refined empirical penalty
% based on "selecting informative moment via Lasso" with Shooting Algorithm
% and Adaptive Algorithm with Latency
%
% INPUT
% g: A n*m matrix of sample moments
% omega: A m*m matrix of sample average variance-covariance matrix of moments
% grad: A m*d matrix of sample average moments gradient
% sgrad: A n*m*d array of sample moments gradient
% t: uniform penalty
%
% OUTPUT
% lambda: A m*d moment selection vector
% gamma: a m*d vector of moment-specific Refined empirical penalty
global h1k
MaxIter=500;
MaxItershooting = 5000;
%OptTolNorm=10^(-6);
OptTolNorm=10^(-5);
B = 10; % length of incubation

w1 = [4,10,15,20,35,50]; % length of latency
[n,m] = size(g);[m,d] = size(grad);
lambda = zeros(m,d);lambda0 = zeros(m,d);
lambdak = zeros(m,d,MaxIter);
gamma = zeros(m,d);
% %initial guess 
%  lambda0 = ones(m,d)*100;

%OLS estimation
  lambda0 = pinv(omega)*grad;%initial guess of lambda
%   %ridge estimation.
%   gammar = sqrt(max(var(omega)))*log(n);
%   gamma0 = gammar.*ones(m,d);
%   tuning = t*gammar;
%   lambda0 = inv(omega+tuning*eye(m))*grad;%initial guess of lambda
  
  Iter = 1;
  %%main loop
  lambda1 = lambda0;
  h1k = zeros(MaxIter,1);
  while Iter <= MaxIter
      tic 
     fprintf( 'Moment selection: Number of iteration:%d \n',Iter);
 
      if Iter <= B
          gamma1 = rep(g,sgrad,lambda1);
          lambda = shooting(omega,grad,t, gamma1,n,MaxItershooting,OptTolNorm);
          lambdak(:,:,Iter)=lambda;
          lambda1 = lambda;
          gamma = gamma1;
          Iter = Iter+1;  
      elseif Iter > B
          lambdap = zeros(m,d);
             if Iter<=50
                 w= w1(1);
             elseif (Iter>50)&&(Iter<=100)
                 w = w1(2);
             elseif (Iter>100)&&(Iter <= 500)
                 w = w1(3);
             elseif (Iter>500)&&(Iter <= 1000)
                 w = w1(4);
             elseif (Iter>1000)&&(Iter <= 2000)
                 w = w1(5);
             elseif (Iter>2000)
                 w = w1(6);
             end
          for i = 1:w
          lambdap = lambdap+lambdak(:,:,Iter-i);
          end
          lambdap = lambdap/w;
          gamma2 = rep(g,sgrad,lambdap);
          lambda = shooting(omega,grad,t, gamma2,n,MaxItershooting,OptTolNorm);
          lambdak(:,:,Iter)=lambda;
          gamma = gamma2;
           h = zeros(m,d);
           h1 = 0;
           for k = 1:w+1
                h = h+lambdak(:,:,Iter+1-k); 
           end         
               h = h/(w+1);
           for j  = 1:w  
               h1 = h1+norm((lambdak(:,:,Iter+1-j)-h),1);
           end
           h1k(Iter,1)=h1;
           if  h1 < OptTolNorm
              break
           end
         Iter = Iter+1;  
      end
      toc
  end
  
  if (Iter >= MaxIter)
        fprintf('%s\n', 'Maximum number of iteration reached, moment selection may not converge.');
        fprintf('Moment selection:Convergence Level of lambda: %d \n',h1);  
  end
  lambda_out = lambdak(:,:,Iter-1);
  gamma_out = gamma;
  
end
