[mfunc,~] = @func;
h = func1(mfunc,10);


function [y, gy] = func(a,b)
      y = (a+1)*b;
      gy = a^b;
end

function s = func1(mfunc,k)
     s = k*mfunc;
end


