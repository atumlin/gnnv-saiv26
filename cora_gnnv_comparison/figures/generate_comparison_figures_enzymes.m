function generate_comparison_figures_enzymes(varargin)
% GENERATE_COMPARISON_FIGURES_ENZYMES - CORA vs GNNV output range figures for ENZYMES
%
% Uses output range plots (vertical bars per class) to directly compare
% bound tightness between CORA (polyZonotope) and GNNV (Star).
%
% Generates:
%   Figure 1: Multi-graph montage at critical epsilon (2x3 grid)
%   Figure 2: Epsilon scaling (3 rows x 5 cols, bars widen with epsilon)
%   Figure 3: Tightness ratio summary (GNNV width / CORA width per class)
%
% Usage:
%   generate_comparison_figures_enzymes()
%   generate_comparison_figures_enzymes('figures', [1 2])
%   generate_comparison_figures_enzymes('n_samples', 200)

%% Parse arguments
p = inputParser;
addParameter(p, 'figures', [1 2 3], @isnumeric);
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
addpath(script_dir, '-begin');  % for plot_output_ranges, plot_tightness_ratio

fig_dir = fullfile(script_dir, 'output');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

model_dir = '/home/verivital/Anne/dev/gnnv2/cora_gnn_verification/experiments/models/ENZYMES_relu_42';

%% Color scheme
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
fprintf('Loaded ENZYMES categorized results: %d both, %d gnnv-only, %d neither\n', ...
    length(results.both), length(results.gnnv_only), length(results.neither));

%% Generate figures
if ismember(1, opts.figures)
    fprintf('\n=== Figure 1: ENZYMES Multi-Graph Montage (Output Ranges) ===\n');
    generate_figure_montage(model_dir, results, colors, fig_dir, opts.n_samples);
end

if ismember(2, opts.figures)
    fprintf('\n=== Figure 2: ENZYMES Epsilon Scaling (Output Ranges) ===\n');
    generate_figure_eps_scaling(model_dir, results, colors, fig_dir, opts.n_samples);
end

if ismember(3, opts.figures)
    fprintf('\n=== Figure 3: ENZYMES Tightness Ratio ===\n');
    generate_figure_tightness(model_dir, results, colors, fig_dir);
end

fprintf('\nAll ENZYMES figures saved to %s\n', fig_dir);
end


%% =========================================================================
%  FIGURE 1: MULTI-GRAPH MONTAGE AT CRITICAL EPSILON
%  =========================================================================

function generate_figure_montage(model_dir, results, colors, fig_dir, n_samples)
eps_val = results.eps_val;
n_classes = results.n_classes;

% Select 2 graphs per category, preferring small graphs
graphs = struct('idx', {}, 'category', {});
categories = {'both', 'gnnv_only', 'neither'};
cat_labels = {'Both Verified', 'GNNV Only', 'Neither Verified'};

for ci = 1:3
    cat_name = categories{ci};
    idx_pool = results.(cat_name);
    if isempty(idx_pool), continue; end
    n_nodes = results.n_nodes(idx_pool);

    small_mask = n_nodes >= 6 & n_nodes <= 25;
    if sum(small_mask) >= 2
        pool = idx_pool(small_mask);
        nodes_pool = n_nodes(small_mask);
    elseif sum(n_nodes >= 4) >= 2
        pool = idx_pool(n_nodes >= 4);
        nodes_pool = n_nodes(n_nodes >= 4);
    else
        pool = idx_pool;
        nodes_pool = n_nodes;
    end

    [~, si] = sort(nodes_pool);
    n_pick = min(2, length(si));
    for k = 1:n_pick
        g = struct('idx', pool(si(k)), 'category', cat_labels{ci});
        graphs(end+1) = g; %#ok<AGROW>
    end
    if n_pick < 2 && length(pool) >= 1
        g = struct('idx', pool(si(end)), 'category', cat_labels{ci});
        graphs(end+1) = g; %#ok<AGROW>
    end
end

n_graphs = min(6, length(graphs));

class_labels = arrayfun(@(c) sprintf('C%d', c), 1:n_classes, 'UniformOutput', false);

fig = figure('Position', [50, 50, 1400, 750], 'Visible', 'off', 'Color', 'w');

for gi = 1:n_graphs
    gidx = graphs(gi).idx;
    cat_label = graphs(gi).category;
    n_nd = results.n_nodes(gidx);

    fprintf('  Graph %d (%s, %d nodes): ', gidx, cat_label, n_nd);

    % Compute reachable sets
    fprintf('CORA...');
    [Y_cora, y_nom, true_cls] = cora_reach_single_graph(model_dir, gidx, eps_val);
    fprintf('GNNV...');
    [Y_gnnv, ~, ~] = gnnv_reach_single_graph(model_dir, gidx, eps_val);

    % Extract bounds
    I_cora = interval(Y_cora);
    cora_lb = infimum(I_cora);
    cora_ub = supremum(I_cora);
    [gnnv_lb, gnnv_ub] = Y_gnnv.getRanges();

    % MC samples
    samples = mc_sample_standard(model_dir, gidx, eps_val, n_samples);

    % Predicted class
    [~, pred_cls] = max(y_nom);

    fprintf('plotting...');
    subplot(2, 3, gi);
    plot_output_ranges(cora_lb, cora_ub, gnnv_lb, gnnv_ub, y_nom, pred_cls, ...
        'class_labels', class_labels, ...
        'title_str', sprintf('%s — Graph %d (%d nodes)', cat_label, gidx, n_nd), ...
        'robustness_label', cat_label, ...
        'show_legend', (gi == 1), ...
        'samples', samples, ...
        'colors', colors);
    fprintf('done\n');
end

sgtitle(sprintf('ENZYMES: Output Ranges at \\epsilon = %.3f (CORA vs GNNV)', eps_val), ...
    'FontSize', 13, 'FontWeight', 'bold');

save_figure(fig, fullfile(fig_dir, 'fig1_montage_enzymes'));
close(fig);
fprintf('  Figure 1 saved.\n');
end


%% =========================================================================
%  FIGURE 2: EPSILON SCALING
%  =========================================================================

function generate_figure_eps_scaling(model_dir, results, colors, fig_dir, n_samples)
n_classes = results.n_classes;
eps_list = [0.005, 0.01, 0.015, 0.02, 0.025];
n_eps = length(eps_list);

% Select representative graphs
graph_list = [];
graph_labels = {};

both_idx = results.both;
both_nodes = results.n_nodes(both_idx);
small_both = both_idx(both_nodes <= 20);
if ~isempty(small_both)
    [~, si] = sort(results.margins_gnnv(small_both));
    graph_list(end+1) = small_both(si(max(1, round(length(si)*0.5))));
    graph_labels{end+1} = 'Both Verified';
end

gnnv_only_idx = results.gnnv_only;
if ~isempty(gnnv_only_idx)
    small_go = gnnv_only_idx(results.n_nodes(gnnv_only_idx) <= 20);
    if isempty(small_go), small_go = gnnv_only_idx; end
    [~, si] = sort(results.n_nodes(small_go));
    graph_list(end+1) = small_go(si(1));
    graph_labels{end+1} = 'GNNV Only';
end

neither_idx = results.neither;
if ~isempty(neither_idx)
    small_n = neither_idx(results.n_nodes(neither_idx) <= 20);
    if isempty(small_n), small_n = neither_idx; end
    [~, si] = sort(results.n_nodes(small_n));
    graph_list(end+1) = small_n(si(1));
    graph_labels{end+1} = 'Neither Verified';
end

n_graphs = length(graph_list);
class_labels = arrayfun(@(c) sprintf('C%d', c), 1:n_classes, 'UniformOutput', false);

fprintf('  %d graphs x %d epsilons\n', n_graphs, n_eps);

fig = figure('Position', [50, 50, 280*n_eps, 280*n_graphs + 40], 'Visible', 'off', 'Color', 'w');

for gi = 1:n_graphs
    gidx = graph_list(gi);
    n_nd = results.n_nodes(gidx);
    fprintf('  Graph %d (%s, %d nodes):\n', gidx, graph_labels{gi}, n_nd);

    for ei = 1:n_eps
        eps = eps_list(ei);
        fprintf('    eps=%.3f: ', eps);

        fprintf('CORA...');
        [Y_cora, y_nom_ei, ~] = cora_reach_single_graph(model_dir, gidx, eps);
        fprintf('GNNV...');
        [Y_gnnv, ~, ~] = gnnv_reach_single_graph(model_dir, gidx, eps);

        I_cora = interval(Y_cora);
        cora_lb = infimum(I_cora);
        cora_ub = supremum(I_cora);
        [gnnv_lb, gnnv_ub] = Y_gnnv.getRanges();

        samples = mc_sample_standard(model_dir, gidx, eps, n_samples);
        [~, pred_cls] = max(y_nom_ei);

        sp_idx = (gi - 1) * n_eps + ei;
        subplot(n_graphs, n_eps, sp_idx);
        plot_output_ranges(cora_lb, cora_ub, gnnv_lb, gnnv_ub, y_nom_ei, pred_cls, ...
            'class_labels', class_labels, ...
            'title_str', '', ...
            'show_legend', (gi == 1 && ei == 1), ...
            'samples', samples, ...
            'colors', colors);

        % Row/column labels
        if gi == 1
            title(sprintf('\\epsilon = %.3f', eps), 'FontSize', 9, 'FontWeight', 'bold');
        end
        if ei == 1
            ylabel({sprintf('%s', graph_labels{gi}), sprintf('Graph %d', gidx), 'Logit Value'}, ...
                'FontSize', 8, 'FontWeight', 'bold');
        end

        fprintf('OK\n');
    end
end

sgtitle('ENZYMES: Output Range Growth with Increasing Perturbation', ...
    'FontSize', 13, 'FontWeight', 'bold');

save_figure(fig, fullfile(fig_dir, 'fig2_eps_scaling_enzymes'));
close(fig);
fprintf('  Figure 2 saved.\n');
end


%% =========================================================================
%  FIGURE 3: TIGHTNESS RATIO SUMMARY
%  =========================================================================

function generate_figure_tightness(model_dir, results, colors, fig_dir)
n_classes = results.n_classes;
eps_val = results.eps_val;

% Collect ratios across many graphs
all_indices = [results.both(:); results.gnnv_only(:); results.neither(:)];
% Cap at 30 graphs to keep runtime reasonable
n_eval = min(30, length(all_indices));
graph_indices = all_indices(1:n_eval);

ratios = zeros(n_classes, n_eval);

fprintf('  Computing tightness ratios for %d graphs...\n', n_eval);
for gi = 1:n_eval
    gidx = graph_indices(gi);
    fprintf('    Graph %d (%d/%d)...', gidx, gi, n_eval);

    [Y_cora, ~, ~] = cora_reach_single_graph(model_dir, gidx, eps_val);
    [Y_gnnv, ~, ~] = gnnv_reach_single_graph(model_dir, gidx, eps_val);

    I_cora = interval(Y_cora);
    cora_w = supremum(I_cora) - infimum(I_cora);
    [gnnv_lb, gnnv_ub] = Y_gnnv.getRanges();
    gnnv_w = gnnv_ub - gnnv_lb;

    % Avoid division by zero
    cora_w(cora_w < 1e-12) = 1e-12;
    ratios(:, gi) = gnnv_w ./ cora_w;
    fprintf('done\n');
end

class_labels = arrayfun(@(c) sprintf('C%d', c), 1:n_classes, 'UniformOutput', false);

fig = figure('Position', [100, 100, 500, 350], 'Visible', 'off', 'Color', 'w');
plot_tightness_ratio(ratios, class_labels, ...
    sprintf('ENZYMES (\\epsilon=%.3f, %d graphs)', eps_val, n_eval), ...
    'colors', colors);

save_figure(fig, fullfile(fig_dir, 'fig3_tightness_enzymes'));
close(fig);
fprintf('  Figure 3 saved.\n');
end


%% =========================================================================
%  MC SAMPLING HELPER (standard datasets: per-element L-inf)
%  =========================================================================

function samples = mc_sample_standard(model_dir, graph_idx, epsilon, n_samples)
% Generate MC samples by perturbing input within L-inf ball and evaluating

mdl = jsondecode(fileread(fullfile(model_dir, 'model_export.json')));
layers = mdl.layers;

data = neuralNetwork.readGNNdata(fullfile(model_dir, 'data_export.json'));
data = data(data{:,'output_label'} == data{:,'target_label'}, :);

X_g = double(data{graph_idx, 'input'}{1});
n_nodes = size(X_g, 1);
edge_idx = double(data{graph_idx, 'edge_index'}{1});
Ahat = build_gcn_adjacency(edge_idx, n_nodes);

% Find output dimension from the last layer with weights (lin or gcn)
n_classes = 0;
for li = length(layers):-1:1
    if ~isempty(layers(li).W) && numel(layers(li).W) > 0
        n_classes = size(layers(li).W, 1);
        break;
    end
end
samples = zeros(n_classes, n_samples);

rng(graph_idx * 42);
for si = 1:n_samples
    dX = (2 * rand(size(X_g)) - 1) * epsilon;
    X_pert = X_g + dX;

    % Forward pass
    H = X_pert';
    for i = 1:length(layers)
        L = layers(i);
        ltype = string(L.type);
        if ltype == "gcn"
            W = double(L.W); b = double(L.b(:));
            H = (W * H) * Ahat + b;
            H = apply_act(H, L.act);
        elseif ltype == "lin"
            W = double(L.W); b = double(L.b(:));
            H = W * H + b;
            H = apply_act(H, L.act);
        elseif ltype == "global_mean_pool"
            H = mean(H, 2);
        end
    end
    samples(:, si) = H(:);
end
end


%% =========================================================================
%  HELPERS
%  =========================================================================

function Ahat = build_gcn_adjacency(edge_idx, n_nodes)
src = edge_idx(1,:) + 1;
dst = edge_idx(2,:) + 1;
G = graph(src, dst);
missNodes = n_nodes - numnodes(G);
if missNodes > 0
    G = addnode(G, missNodes);
end
G = addedge(G, (1:n_nodes)', (1:n_nodes)');
G = simplify(G, 'keepselfloops');
A = full(adjacency(G));
deg = sum(A, 1);
D_inv_sqrt = diag(1 ./ sqrt(deg));
Ahat = D_inv_sqrt * A * D_inv_sqrt;
end

function H = apply_act(H, act)
act = string(act);
if act == "tanh"
    H = tanh(H);
elseif act == "relu"
    H = max(H, 0);
end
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
