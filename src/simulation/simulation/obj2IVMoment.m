function [g,im_grad] = obj2IVMoment(x,p,beta)
y = x(:,1);ex = x(:,2);w = x(:,3);z = x(:,4:end);IV = [w,z];
g = IV'*(y-ex*beta(1)-w*beta(2));

im_grad =  IV'*[-ex,-w].*p;

end