function val = lasso(lambda,beta,x,objfun)
[moments,~]=unpackMoments(beta,x,objfun);
g = mean(moments);
if any(isnan(g))
   val = 1e20*length(g);
   return
end
val = g*lambda*lambda'*g';
end