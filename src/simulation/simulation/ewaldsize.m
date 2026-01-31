function size = ewaldsize(s,a)
k = std(s);
size = sum(s>=a-1.96*k&s<=a+1.96*k)/length(s);
end