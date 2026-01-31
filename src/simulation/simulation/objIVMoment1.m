function [y,grad] = objIVMoment1 (theta1,Yz,Xz,n)
    
    theta = theta1(:);
    y = (Yz - Xz*theta)/sqrt(n);
    
    grad = -2*Xz/sqrt(n);

end