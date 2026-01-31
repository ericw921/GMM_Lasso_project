function val = gmmobj(beta,data,w)
[g1,~]=objIVMoment(data,beta);
g = g1(:);
if any(isnan(g))
   val = 1e20*length(g);
   return
end
val = g'*w*g;
end