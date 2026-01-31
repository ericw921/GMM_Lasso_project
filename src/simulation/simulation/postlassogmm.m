function val = postlassogmm(beta,x,a,w,objfun)
[moments1,~]=unpackMoments(beta,x,objfun);
moments = moments1(:,a);w1 = w(a,a);
g = sum(moments);
val = g*w1*g';
end