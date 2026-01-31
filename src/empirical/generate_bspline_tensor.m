function [B_tensor, basis_dims,idx_combinations] = generate_bspline_tensor(X, degree, num_knots)
% 生成张量积 B-spline 基函数矩阵（多维输入）
%
% 输入:
%   X          - 数据矩阵 (n × k)，k 个自变量
%   degree     - B-spline 次数（标量或 k×1 向量，每维可不同）
%   num_knots  - 内部节点数（标量或 k×1 向量，每维可不同）
%
% 输出:
%   B_tensor   - 张量积基函数矩阵 (n × prod(basis_dims))
%   basis_dims - 每个维度的基函数数量 (1 × k)
%   idx_combinations - 张量积函数的组合索引

    [n, k] = size(X);
    
    % 处理标量输入（所有维度相同）
    if isscalar(degree)
        degree = repmat(degree, k, 1);
    end
    if isscalar(num_knots)
        num_knots = repmat(num_knots, k, 1);
    end
    
    % 为每个维度生成一维 B-spline 基函数
    B_marginal = cell(1, k);
    basis_dims = zeros(1, k);
    
    for j = 1:k
        [B_marginal{j}, ~] = generate_bspline(X(:, j), degree(j), num_knots(j));
        basis_dims(j) = size(B_marginal{j}, 2);
    end
    
    % 计算张量积（所有可能的乘积组合）
    total_basis = prod(basis_dims);
    B_tensor = zeros(n, total_basis);
    
    % 生成所有基函数索引的组合
%     idx_grid = cell(1, k);
%     [idx_grid{:}] = ndgrid(1:basis_dims(1), 1:basis_dims(2:end));
    idx_grid = cell(1, k);
    grid_args = cell(1, k);
    for j = 1:k
        grid_args{j} = 1:basis_dims(j);
    end
    [idx_grid{:}] = ndgrid(grid_args{:});
    
    
    idx_combinations = zeros(total_basis, k);
    for j = 1:k
        idx_combinations(:, j) = idx_grid{j}(:);
    end
    
    % 计算张量积基函数
    for m = 1:total_basis
        B_tensor(:, m) = ones(n, 1);
        for j = 1:k
            B_tensor(:, m) = B_tensor(:, m) .* B_marginal{j}(:, idx_combinations(m, j));
        end
    end
end
