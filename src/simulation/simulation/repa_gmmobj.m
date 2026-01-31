function [y,grad] = repa_gmmobj(tt,g_q, g_k, w,q,k,p,n)

theta = tt(1:p); beta = tt(p+1:end).*sqrt(n);
%creat objective and gradient functions
 [y1, grad1] = g_q(theta); [y2,grad2] = g_k(theta);
 y_q = y1(:); y_k = y2(:);
 y = [y_q',(y_k-beta)']*w*[y_q; y_k-beta];
 
 
 grad = [grad1, zeros(q,k) ;grad2, eye(k).*sqrt(n)]' *w*[y_q;y_k-beta];
 
%
end