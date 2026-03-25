function [res, evResult] = cora_graph_classification_eval(NUM_CHECKS, model_dir, DELTA, varargin)
% CORA_GRAPH_CLASSIFICATION_EVAL - CORA verification for graph classification
% Feature-only L∞ perturbation (no edge removal) on ENZYMES/PROTEINS models.
%
% Inputs:
%   NUM_CHECKS : number of graphs to verify (default: all correctly classified)
%   model_dir  : path to model directory (contains model_export.json, data_export.json)
%   DELTA      : L∞ perturbation radius per feature element
%   varargin   : optional graph_indices (1-indexed into correct set)
%
% Outputs:
%   res       : true if all sanity checks pass
%   evResult  : struct with verification results

if nargin < 4
    graph_indices = [];
else
    graph_indices = varargin{1};
end

% Load model using CORA's native reader
nn = neuralNetwork.readGNNetwork(fullfile(model_dir, 'model_export.json'));
data = neuralNetwork.readGNNdata(fullfile(model_dir, 'data_export.json'));

% Filter to correctly classified
data = data(data{:,'output_label'} == data{:,'target_label'}, :);
n_total = height(data);

% Select graphs
if ~isempty(graph_indices)
    sel = graph_indices(graph_indices <= n_total);
    NUM_CHECKS = length(sel);
    data = data(sel, :);
elseif isempty(NUM_CHECKS) || NUM_CHECKS <= 0
    NUM_CHECKS = n_total;
else
    NUM_CHECKS = min(NUM_CHECKS, n_total);
    data = data(1:NUM_CHECKS, :);
end

fprintf('[CORA] Model: %s\n', model_dir);
fprintf('[CORA] DELTA=%.4g, graphs=%d/%d\n', DELTA, NUM_CHECKS, n_total);

% Result storage
tol = 1e-14;
resvec = false(1, NUM_CHECKS);
resVerifiedSet = false(1, NUM_CHECKS);
timeSet = nan(1, NUM_CHECKS);
numNodes = nan(1, NUM_CHECKS);
numEdges = nan(1, NUM_CHECKS);
counterFailed = 0;
MEs = {};
failedIdx = [];

for k = 1:NUM_CHECKS
    try
        % Construct graph and extract data
        Xorg = data{k, 'input'}{1};  % N x F
        x_vec = reshape(Xorg, [], 1);  % vectorized (N*F x 1)
        y_ref = data{k, 'output'}';   % column vector
        target_label = data{k, 'target_label'} + 1;  % 1-indexed

        % Build MATLAB graph (matching CORA's aux_create_graph)
        edge_idx = data{k, 'edge_index'}{1};
        n_nodes = size(Xorg, 1);
        G = aux_create_graph(n_nodes, edge_idx);

        numNodes(k) = G.numnodes;
        numEdges(k) = G.numedges;

        % Reset and set graph
        nn.resetGNN();
        options.nn = struct();
        options.nn.graph = G;

        % Sanity check: nominal forward pass
        y_pred = nn.evaluate(x_vec, options);
        resvec(k) = compareMatrices(y_pred, y_ref, tol);

        % Feature-only L∞ perturbation (per-element, matching GNNV)
        nn.resetGNN();
        options.nn = struct();
        options.nn.graph = G;
        options.nn.num_generators = 10000;

        if DELTA == 0
            X = polyZonotope(x_vec);
        else
            X = compact(polyZonotope(x_vec, DELTA * diag(ones(size(x_vec)))));
        end

        % Propagate and verify
        t0 = tic;
        Y = nn.evaluate(X, options);
        resVerifiedSet(k) = aux_isVerified(Y, target_label);
        timeSet(k) = toc(t0);

        nn.resetGNN();

        if mod(k, 10) == 0 || k == NUM_CHECKS
            fprintf('  [%d/%d] verified=%d, avg=%.2fs/graph\n', ...
                k, NUM_CHECKS, sum(resVerifiedSet(1:k)), mean(timeSet(1:k), 'omitnan'));
        end

    catch ME
        counterFailed = counterFailed + 1;
        MEs{end+1} = ME;
        failedIdx(end+1) = k;
        fprintf('  [Graph %d] FAILED: %s\n', k, ME.message);
    end
end

% Gather results
evResult = struct;
evResult.NUM_CHECKS = NUM_CHECKS;
evResult.MODEL = model_dir;
evResult.DELTA = DELTA;
evResult.resvec = resvec;
evResult.resVerifiedSet = resVerifiedSet;
evResult.timeSet = timeSet;
evResult.numNodes = numNodes;
evResult.numEdges = numEdges;
evResult.counterFailed = counterFailed;
evResult.MEs = MEs;
evResult.failedIdx = failedIdx;

res = all(resvec);

fprintf('  Sanity: %.2f%% | Verified: %d/%d (%.1f%%) | Time: %.1fs (%.2fs/graph) | Failed: %d\n', ...
    100*mean(resvec), sum(resVerifiedSet), NUM_CHECKS, 100*mean(resVerifiedSet), ...
    sum(timeSet, 'omitnan'), mean(timeSet, 'omitnan'), counterFailed);
end

%% -----------------------------------------------------------------------
function G = aux_create_graph(numNodes, adj_list)
adj_list = adj_list + 1;  % 0-indexed to 1-indexed
G = graph(adj_list(1,:), adj_list(2,:));

% Add missing nodes
missNodes = numNodes - height(G.Nodes);
if missNodes > 0
    G = addnode(G, missNodes);
end

% Add self-loops
G = addedge(G, 1:numNodes, 1:numNodes);
G = simplify(G, 'keepselfloops');
end

%% -----------------------------------------------------------------------
function res = aux_isVerified(Y, target_label)
% Verify using argmax: subtract target from all others, check all <= 0
W = eye(length(Y.c));
W(:, target_label) = W(:, target_label) - 1;
Y = W * Y;
I = interval(Y);
res = all(I.sup <= 0);
end
