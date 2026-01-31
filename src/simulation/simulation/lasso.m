function val = lasso(lambda,beta,x,objfun)
[moments,~]=unpackMoments(beta,x,objfun);
g = mean(moments);
val = g*lambda*lambda'*g';
end