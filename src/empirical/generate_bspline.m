function [B, knots] = generate_bspline(x, degree, num_interior_knots)
% 使用 NURBS Toolbox 中的 basisfun + findspan 生成 B-spline 基函数矩阵
%
% 输入:
%   x                    - 数据点 (n×1)
%   degree               - B-spline 次数 (p)
%   num_interior_knots   - 内部节点数
%
% 输出:
%   B      - 基函数矩阵 (n × num_basis)
%   knots  - 节点向量

    x = x(:);
    n = length(x);
    x_min = min(x);
    x_max = max(x);
    
    % 生成内部节点（均匀分布）
    if num_interior_knots > 0
        interior_knots = linspace(x_min, x_max, num_interior_knots + 2);
        interior_knots = interior_knots(2:end-1);
    else
        interior_knots = [];
    end
    
    % 构造完整节点向量（边界重复 degree+1 次）
    knots = [repmat(x_min, 1, degree+1), interior_knots, repmat(x_max, 1, degree+1)];
    
    % 基函数数量
    num_basis = length(knots) - degree - 1;
    
    % 初始化基函数矩阵
    B = zeros(n, num_basis);
    
    % 对每个数据点计算基函数
    for i = 1:n
        % 找到 x(i) 所在的节点区间
        span = findspan(num_basis-1, degree, x(i), knots);
        
        % 计算该点的非零基函数（degree+1 个）
        N = basisfun(span, x(i), degree, knots);
        
        % 填入矩阵（只有 span-degree+1 到 span+1 这几列非零）
        B(i, span-degree+1:span+1) = N;
        %B(i, span-degree:span) = N(:).';
    end
end