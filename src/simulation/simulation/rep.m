function [gamma] = rep(g,sgrad,lambda)
%This function calculate:
%Refined Empirical Penalty
%based on "selecting informative moment via Lasso" 

%INPUT
% g: A n*m matrix of sample moments
% sgrad: A n*m*d array of sample moments gradients
% lambda: A m*d matrix of preliminary guess of lambda
%OUTPUT
%gamma: A m*d vector of moment-specific Refined empirical penalty

[n,m] = size(g);[n,m,d] = size(sgrad);
     %Refined Empirical Penalty
     for i = 1:d
         for j = 1:m
             
         gamma(j,i)=sqrt(var(g(:,j).*g*lambda(:,i)))+sqrt(var(sgrad(:,j,i)));
            
         end
     end
end