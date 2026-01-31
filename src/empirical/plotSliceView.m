function plotSliceView(M)
    P = M(M(:, 4) == 1, 1:3);
    
    % 找出 Z 轴 (Dim 3) 有哪些层
    z_layers = unique(P(:, 3));
    nLayers = length(z_layers);
    
    figure('Color', 'w', 'Name', 'Slice View');
    
    % 自动计算子图行列数
    cols = ceil(sqrt(nLayers));
    rows = ceil(nLayers / cols);
    
    for k = 1:nLayers
        layer_idx = z_layers(k);
        % 提取当前层的数据
        layer_pts = P(P(:, 3) == layer_idx, :);
        
        subplot(rows, cols, k);
        % 画出这一层的点 (XY视图)
        scatter(layer_pts(:, 1), layer_pts(:, 2), 40, 's', 'filled');
        
        grid on; box on;
        axis([min(P(:,1))-1, max(P(:,1))+1, min(P(:,2))-1, max(P(:,2))+1]);
        %title(['Dim 3 (k) = ', num2str(layer_idx)]);
        title(sprintf('$$B_{3,%d}$$,FamilyIncome',layer_idx),'Interpreter','latex');
        xlabel('$$\mathcal{B}_{1}$$, MotherEdu','Interpreter','latex'); 
        ylabel('$$\mathcal{B}_{2}$$, FatherEdu','Interpreter','latex');
    end
end