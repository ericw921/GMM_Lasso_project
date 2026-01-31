function plotVoxelSpline(M)
% PLOTVOXELSPLINE Visualizes 3D indices as Voxels (Cubes).
%
% Input: M - m x 4 matrix [i, j, k, flag]
%        (Only rows with flag=1 are plotted)

    % 1. 提取被选中的索引
    P = M(M(:, 4) == 1, 1:3);
    if isempty(P), warning('No data'); return; end
    
    % 2. 准备绘图
    figure('Color', 'w', 'Name', 'Voxel Plot');
    view(30, 30); axis equal; grid on; box on;
    xlabel('$$\mathcal{B}_{1}$$, Maternal Education','Interpreter','latex','FontSize',14); 
    ylabel('$$\mathcal{B}_{2}$$, Paternal Education','Interpreter','latex','FontSize',14); 
    zlabel('$$\mathcal{B}_{3}$$, Family Income','Interpreter','latex','FontSize',14);
    hold on;
    
    % 设置光照，让立方体有立体感
    light('Position',[-1 -1 1],'Style','infinite');
    light('Position',[1 1 1],'Style','infinite');
    lighting flat; 
    
    % 3. 定义一个标准立方体的 8 个顶点 (相对于中心 0,0,0)
    % 这里的立方体边长设为 0.8，留一点缝隙(0.2)看起来更像积木，方便区分个体
    d = 0.3; % 半边长
    base_verts = [
        -d -d -d;  -d  d -d;  d  d -d;  d -d -d; ... % 底面 4 点
        -d -d  d;  -d  d  d;  d  d  d;  d -d  d      % 顶面 4 点
    ];
    
    % 定义立方体的 6 个面 (由顶点索引组成)
    faces = [
        1 2 3 4; % 底面
        5 6 7 8; % 顶面
        1 2 6 5; % 左面
        2 3 7 6; %后面
        3 4 8 7; % 右面
        4 1 5 8  % 前面
    ];
    
    % 4. 循环绘制每一个体素 (使用 Patch)
    % 颜色设为天蓝色，边框设为深灰
    faceColor = [0.3 0.6 0.9]; 
    edgeColor = [0.2 0.2 0.2];
    
    for n = 1:size(P, 1)
        % 获取当前中心坐标
        cx = P(n, 1);
        cy = P(n, 2);
        cz = P(n, 3);
        
        % 将标准顶点平移到当前坐标
        verts = base_verts + [cx cy cz];
        
        % 绘制立方体
        patch('Vertices', verts, 'Faces', faces, ...
              'FaceColor', faceColor, ...
              'EdgeColor', edgeColor, ...
              'FaceAlpha', 1.0); % Alpha=1 代表不透明，实体感强
    end
    
    %title('3D Index Grid Visualization');
    
    % 调整坐标轴范围
    xlim([min(P(:,1))-1, max(P(:,1))+1]);
    ylim([min(P(:,2))-1, max(P(:,2))+1]);
    zlim([min(P(:,3))-1, max(P(:,3))+1]);
    
    hold off;
end