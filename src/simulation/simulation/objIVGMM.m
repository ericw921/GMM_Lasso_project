function [y, grad] = objIVGMM (theta,Yz,Xz,W,n)
   
    y = (Yz- Xz*theta)'*W*(Yz - Xz*theta)/n;
    
    grad = 2*Xz'*W*Xz*theta-2*Xz'*W*Yz/n;
end
