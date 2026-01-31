 function [sd] = corevc(cbapmmom,cbapgrad,weight,o,option)
%function [sd] = varcov(cbapmmom,cbapgrad,weight)
%this function calculates asymptotic variance of GMM 
%Input
% cbapmmom: a T*m matrix of sample moments
% cbapgrad: a T*m*p, which is the gradients of sample moments
% weight: mxm weighting matrix for GMM
% o: consistent estimation of covariance matrix of moments
% option:         if option = 1, we will calculate VC by Sandwich form
%                 if option = 2, we will calculate the Optimal VC
%                 if option = 3, we will use o and calculate VC by Sandwich
%                 if option = 4, we will use o and calculate the optimal VC  

% Output
% sd: p*p variance-covariance matrix

[T,m,p] = size(cbapgrad);
egrad = zeros(m,p);
if p>1
    for i = 1:p
        egrad(:,i) = sum(cbapgrad(:,:,i));
    end
elseif p==1
    egrad1 = sum(cbapgrad);
    egrad = egrad1(:);
end

if (option == 1)||(option == 2)
   %c_cbapmmom = cbapmmom - kron(mean(cbapmmom),ones(T,1));
   c_cbapmmom = cbapmmom;
   vc = c_cbapmmom'*c_cbapmmom;
elseif option==0
    vc = o;
end
if (option == 2) || (option ==4)
    sd = pinv(egrad'*pinv(vc)*egrad)/T;
elseif (option ==1) || (option ==3)
    sd = pinv(egrad'*weight*egrad)*egrad'*weight*vc*weight*egrad*pinv(egrad'*weight*egrad)/T;
end
end