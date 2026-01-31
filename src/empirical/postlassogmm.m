function val = postlassogmm(beta,x,a,w,objfun)
[moments1,~]=unpackMoments(beta,x,objfun);
moments = moments1(:,a);w1 = w(a,a);
g = mean(moments);
if any(isnan(g))
   val = 1e20*length(g);
   return
end
val = g*pinv(w1)*g';
end