function categorize_graphs_enzymes()
% CATEGORIZE_GRAPHS_ENZYMES - Classify all ENZYMES graphs by verification outcome
% at eps=0.02 for both CORA and GNNV.
%
% Outputs: saves categorized_graphs_enzymes.mat with per-graph results

%% Setup paths
CORA_ROOT = '/home/verivital/Anne/dev/gnnv2/cora_gnn_verification/cora';
NNV_ROOT = '/home/verivital/Anne/dev/gnnv2/nnv';
addpath(genpath(CORA_ROOT), '-begin');
addpath(genpath(NNV_ROOT), '-begin');

script_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(script_dir, '..', 'cora'), '-begin');
addpath(fullfile(script_dir, '..', 'gnnv'), '-begin');

model_dir = '/home/verivital/Anne/dev/gnnv2/cora_gnnv_comparison/training/models/ENZYMES_relu_4';
eps_val = 0.01;  % At 0.01: CORA=5/77, GNNV=13/77 — good differentiation

%% Load data for graph sizes
data = neuralNetwork.readGNNdata(fullfile(model_dir, 'data_export.json'));
data = data(data{:,'output_label'} == data{:,'target_label'}, :);
n_graphs = height(data);
fprintf('ENZYMES: %d correctly classified graphs\n', n_graphs);

%% Categorize each graph
cora_verified = false(n_graphs, 1);
gnnv_verified = false(n_graphs, 1);
cora_time = zeros(n_graphs, 1);
gnnv_time = zeros(n_graphs, 1);
n_nodes_arr = zeros(n_graphs, 1);
margins_cora = zeros(n_graphs, 1);
margins_gnnv = zeros(n_graphs, 1);

for g = 1:n_graphs
    X_g = double(data{g, 'input'}{1});
    n_nodes_arr(g) = size(X_g, 1);

    % CORA
    t0 = tic;
    try
        [Y_cora, y_nom, ~] = cora_reach_single_graph(model_dir, g, eps_val);
        cora_time(g) = toc(t0);
        I_cora = interval(Y_cora);
        lb_c = infimum(I_cora);
        ub_c = supremum(I_cora);
        [~, pred_cls] = max(y_nom);
        other_ub = max(ub_c([1:pred_cls-1, pred_cls+1:end]));
        cora_verified(g) = lb_c(pred_cls) > other_ub;
        margins_cora(g) = lb_c(pred_cls) - other_ub;
    catch e
        cora_time(g) = toc(t0);
        fprintf('  Graph %d CORA error: %s\n', g, e.message);
    end

    % GNNV
    t0 = tic;
    try
        [Y_gnnv, ~, ~] = gnnv_reach_single_graph(model_dir, g, eps_val);
        gnnv_time(g) = toc(t0);
        [lb_g, ub_g] = Y_gnnv.getRanges();
        [~, pred_cls] = max(y_nom);
        other_ub_g = max(ub_g([1:pred_cls-1, pred_cls+1:end]));
        gnnv_verified(g) = lb_g(pred_cls) > other_ub_g;
        margins_gnnv(g) = lb_g(pred_cls) - other_ub_g;
    catch e
        gnnv_time(g) = toc(t0);
        fprintf('  Graph %d GNNV error: %s\n', g, e.message);
    end

    if mod(g, 10) == 0
        fprintf('  %d/%d done (CORA: %d verified, GNNV: %d verified)\n', ...
            g, n_graphs, sum(cora_verified(1:g)), sum(gnnv_verified(1:g)));
    end
end

%% Categorize
both = cora_verified & gnnv_verified;
gnnv_only = ~cora_verified & gnnv_verified;
cora_only = cora_verified & ~gnnv_verified;
neither = ~cora_verified & ~gnnv_verified;

fprintf('\n=== ENZYMES Results at eps=%.3f ===\n', eps_val);
fprintf('Both verified:  %d\n', sum(both));
fprintf('GNNV only:      %d\n', sum(gnnv_only));
fprintf('CORA only:      %d\n', sum(cora_only));
fprintf('Neither:        %d\n', sum(neither));

%% Save results
results = struct();
results.eps_val = eps_val;
results.n_graphs = n_graphs;
results.n_classes = 6;
results.cora_verified = cora_verified;
results.gnnv_verified = gnnv_verified;
results.cora_time = cora_time;
results.gnnv_time = gnnv_time;
results.n_nodes = n_nodes_arr;
results.margins_cora = margins_cora;
results.margins_gnnv = margins_gnnv;
results.both = find(both);
results.gnnv_only = find(gnnv_only);
results.cora_only = find(cora_only);
results.neither = find(neither);

save(fullfile(script_dir, 'categorized_graphs_enzymes.mat'), 'results');
fprintf('Saved categorized_graphs_enzymes.mat\n');

%% Print good candidates
fprintf('\n=== Good candidates (4-15 nodes) ===\n');
small = n_nodes_arr >= 4 & n_nodes_arr <= 15;

fprintf('Both verified (small): ');
idx = find(both & small);
for i = 1:min(5, length(idx))
    fprintf('%d(n=%d,m=%.3f) ', idx(i), n_nodes_arr(idx(i)), margins_gnnv(idx(i)));
end
fprintf('\n');

fprintf('GNNV only (small):    ');
idx = find(gnnv_only & small);
for i = 1:min(5, length(idx))
    fprintf('%d(n=%d,m=%.3f) ', idx(i), n_nodes_arr(idx(i)), margins_gnnv(idx(i)));
end
fprintf('\n');

fprintf('Neither (small):      ');
idx = find(neither & small);
for i = 1:min(5, length(idx))
    fprintf('%d(n=%d,m=%.3f) ', idx(i), n_nodes_arr(idx(i)), margins_gnnv(idx(i)));
end
fprintf('\n');
end
