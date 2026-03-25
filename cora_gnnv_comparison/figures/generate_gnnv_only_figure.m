function generate_gnnv_only_figure(varargin)
% GENERATE_GNNV_ONLY_FIGURE - Single-row ENZYMES figure showing GNNV-only
% verified graph across three epsilon levels.
%
% Shows one representative graph where GNNV verifies but CORA does not,
% at eps = 0.005, 0.01, 0.02.
%
% Usage:
%   generate_gnnv_only_figure()

%% Parse arguments
p = inputParser;
addParameter(p, 'n_samples', 100, @isnumeric);
parse(p, varargin{:});
opts = p.Results;

%% Setup paths
CORA_ROOT = '/home/verivital/Anne/dev/gnnv2/cora_gnn_verification/cora';
NNV_ROOT = '/home/verivital/Anne/dev/gnnv2/nnv';
addpath(genpath(CORA_ROOT), '-begin');
addpath(genpath(NNV_ROOT), '-begin');

script_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(script_dir, '..', 'cora'), '-begin');
addpath(fullfile(script_dir, '..', 'gnnv'), '-begin');
addpath(script_dir, '-begin');

fig_dir = fullfile(script_dir, 'output');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

model_dir = '/home/verivital/Anne/dev/gnnv2/cora_gnnv_comparison/training/models/ENZYMES_relu_4';

%% Colors
colors = struct();
colors.cora = [0.0, 0.45, 0.7];
colors.gnnv = [0.85, 0.33, 0.10];

%% Load categorized graph data
cat_file = fullfile(script_dir, 'categorized_graphs_enzymes.mat');
if ~exist(cat_file, 'file')
    error('Run categorize_graphs_enzymes.m first to generate categorized_graphs_enzymes.mat');
end
cat = load(cat_file);
results = cat.results;

%% Select one GNNV-only graph (prefer small)
gnnv_only_idx = results.gnnv_only;
if isempty(gnnv_only_idx)
    error('No GNNV-only graphs found');
end
gnnv_nodes = results.n_nodes(gnnv_only_idx);
small_mask = gnnv_nodes >= 6 & gnnv_nodes <= 25;
if any(small_mask)
    pool = gnnv_only_idx(small_mask);
    pool_nodes = gnnv_nodes(small_mask);
else
    pool = gnnv_only_idx;
    pool_nodes = gnnv_nodes;
end
[~, si] = sort(pool_nodes);
gidx = pool(si(1));
n_nd = results.n_nodes(gidx);

fprintf('Selected Graph %d (%d nodes) - GNNV Only\n', gidx, n_nd);

%% Generate figure: 1 row x 3 columns (eps=0.005, eps=0.01, zoom on C2 at eps=0.01)
eps_list = [0.005, 0.01];
n_classes = results.n_classes;
class_labels = arrayfun(@(c) sprintf('C%d', c), 1:n_classes, 'UniformOutput', false);

% Store bounds for the zoom panel
stored = struct();

fig = figure('Position', [50, 50, 350*3, 300], 'Visible', 'off', 'Color', 'w');

for ei = 1:2
    eps = eps_list(ei);
    fprintf('  eps=%.3f: ', eps);

    fprintf('CORA...');
    [Y_cora, y_nom, ~] = cora_reach_single_graph(model_dir, gidx, eps);
    fprintf('GNNV...');
    [Y_gnnv, ~, ~] = gnnv_reach_single_graph(model_dir, gidx, eps);

    I_cora = interval(Y_cora);
    cora_lb = infimum(I_cora);
    cora_ub = supremum(I_cora);
    [gnnv_lb, gnnv_ub] = Y_gnnv.getRanges();

    [~, pred_cls] = max(y_nom);

    subplot(1, 3, ei);
    plot_output_ranges(cora_lb, cora_ub, gnnv_lb, gnnv_ub, y_nom, pred_cls, ...
        'class_labels', class_labels, ...
        'title_str', sprintf('(%c) \\epsilon = %.3f', 'a' + ei - 1, eps), ...
        'show_legend', (ei == 1), ...
        'colors', colors);

    % Store eps=0.01 bounds and axis handle for zoom panel
    if ei == 2
        stored.cora_lb = cora_lb;
        stored.cora_ub = cora_ub;
        stored.gnnv_lb = gnnv_lb;
        stored.gnnv_ub = gnnv_ub;
        stored.y_nom = y_nom;
        stored.pred_cls = pred_cls;
        ax2 = gca;  % save handle for annotation
    end

    fprintf('done\n');
end

%% Panel 3: Zoomed view of predicted class region at eps=0.01
fprintf('  Generating zoom panel...');

pc = stored.pred_cls;
% Find the nearest competitor class (highest upper bound excluding predicted)
other_ubs_cora = stored.cora_ub;
other_ubs_cora(pc) = -inf;
[~, competitor] = max(other_ubs_cora);

% Show predicted class and its nearest competitor zoomed in
all_neighbors = unique([max(1,pc-1), pc, min(n_classes,pc+1), competitor]);
all_neighbors = sort(all_neighbors);
n_show = length(all_neighbors);

bar_w = 0.2;
cap_w = 0.1;

ax3 = subplot(1, 3, 3);
hold(ax3, 'on');

% Draw bars
for ki = 1:n_show
    ci = all_neighbors(ki);

    % CORA bar
    xc = ki - bar_w;
    plot(ax3, [xc xc], [stored.cora_lb(ci) stored.cora_ub(ci)], '-', ...
        'Color', colors.cora, 'LineWidth', 3.5);
    plot(ax3, [xc-cap_w xc+cap_w], [stored.cora_lb(ci) stored.cora_lb(ci)], '-', ...
        'Color', colors.cora, 'LineWidth', 2.5);
    plot(ax3, [xc-cap_w xc+cap_w], [stored.cora_ub(ci) stored.cora_ub(ci)], '-', ...
        'Color', colors.cora, 'LineWidth', 2.5);

    % GNNV bar
    xg = ki + bar_w;
    plot(ax3, [xg xg], [stored.gnnv_lb(ci) stored.gnnv_ub(ci)], '-', ...
        'Color', colors.gnnv, 'LineWidth', 3.5);
    plot(ax3, [xg-cap_w xg+cap_w], [stored.gnnv_lb(ci) stored.gnnv_lb(ci)], '-', ...
        'Color', colors.gnnv, 'LineWidth', 2.5);
    plot(ax3, [xg-cap_w xg+cap_w], [stored.gnnv_ub(ci) stored.gnnv_ub(ci)], '-', ...
        'Color', colors.gnnv, 'LineWidth', 2.5);

    % Nominal
    plot(ax3, ki, stored.y_nom(ci), 'kx', 'MarkerSize', 10, 'LineWidth', 2.5);
end

% Highlight predicted class background
x_pred = find(all_neighbors == pc);
yl = ylim(ax3);
fill(ax3, [x_pred-0.4, x_pred+0.4, x_pred+0.4, x_pred-0.4], ...
    [yl(1), yl(1), yl(2), yl(2)], ...
    [0.18, 0.80, 0.44], 'FaceAlpha', 0.08, 'EdgeColor', 'none');
uistack(findobj(ax3, 'Type', 'line'), 'top');

hold(ax3, 'off');

zoom_labels = arrayfun(@(c) sprintf('C%d', c), all_neighbors, 'UniformOutput', false);
set(ax3, 'XTick', 1:n_show, 'XTickLabel', zoom_labels);
xlim(ax3, [0.4, n_show+0.6]);
xlabel(ax3, 'Output Class', 'FontSize', 14);
ylabel(ax3, 'Logit Value', 'FontSize', 14);
title(ax3, '(c) Zoom of (b): C1–C3', 'FontSize', 16, 'FontWeight', 'bold');
grid(ax3, 'on'); box(ax3, 'on');
set(ax3, 'GridLineStyle', '--', 'GridAlpha', 0.2, 'FontSize', 12);

%% Draw dashed rectangle on panel 2 around C1-C3
hold(ax2, 'on');
focus_cis = all_neighbors;  % C1, C2, C3
rect_x1 = focus_cis(1) - 0.45;
rect_x2 = focus_cis(end) + 0.45;
rect_y1 = min([stored.cora_lb(focus_cis); stored.gnnv_lb(focus_cis)]) - 1;
rect_y2 = max([stored.cora_ub(focus_cis); stored.gnnv_ub(focus_cis)]) + 1;
rectangle(ax2, 'Position', [rect_x1, rect_y1, rect_x2-rect_x1, rect_y2-rect_y1], ...
    'EdgeColor', [0.6 0.0 0.0], 'LineStyle', '--', 'LineWidth', 1.5);
hold(ax2, 'off');

drawnow;

fprintf('done\n');

save_figure(fig, fullfile(fig_dir, 'rq3_gnnv_only_enzymes'));
close(fig);
fprintf('Figure saved to %s\n', fullfile(fig_dir, 'rq3_gnnv_only_enzymes.pdf'));
end


function save_figure(fig, filepath_base)
saveas(fig, [filepath_base, '.png']);
fig.Units = 'inches';
fig_pos = fig.Position;
fig.PaperUnits = 'inches';
fig.PaperSize = [fig_pos(3), fig_pos(4)];
fig.PaperPosition = [0, 0, fig_pos(3), fig_pos(4)];
print(fig, [filepath_base, '.pdf'], '-dpdf', '-vector');
end
