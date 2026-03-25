function [Y, y_nom, true_cls] = cora_reach_single_graph(model_dir, graph_idx, epsilon)
% CORA_REACH_SINGLE_GRAPH - Compute output polyZonotope for a single graph
%
% Inputs:
%   model_dir  : path to model directory (model_export.json, data_export.json)
%   graph_idx  : 1-indexed into correctly classified set
%   epsilon    : L∞ perturbation radius
%
% Outputs:
%   Y         : output polyZonotope (C-dimensional)
%   y_nom     : nominal output vector (C x 1)
%   true_cls  : true class label (1-indexed)

%% Load model and data
nn = neuralNetwork.readGNNetwork(fullfile(model_dir, 'model_export.json'));
data = neuralNetwork.readGNNdata(fullfile(model_dir, 'data_export.json'));

% Filter to correctly classified
data = data(data{:,'output_label'} == data{:,'target_label'}, :);
n_total = height(data);

if graph_idx > n_total
    error('graph_idx=%d exceeds %d correctly classified graphs', graph_idx, n_total);
end

%% Extract graph data
Xorg = data{graph_idx, 'input'}{1};  % N x F
x_vec = reshape(Xorg, [], 1);        % (N*F x 1)
true_cls = double(data{graph_idx, 'target_label'}) + 1;  % 1-indexed

% Build MATLAB graph with self-loops
edge_idx = data{graph_idx, 'edge_index'}{1};
n_nodes = size(Xorg, 1);
G = aux_create_graph(n_nodes, edge_idx);

%% Nominal forward pass
nn.resetGNN();
options.nn = struct();
options.nn.graph = G;
y_nom = nn.evaluate(x_vec, options);

%% Reachability with perturbation
nn.resetGNN();
options.nn = struct();
options.nn.graph = G;
options.nn.num_generators = 10000;

if epsilon == 0
    X = polyZonotope(x_vec);
else
    X = compact(polyZonotope(x_vec, epsilon * diag(ones(size(x_vec)))));
end

Y = nn.evaluate(X, options);
nn.resetGNN();
end

%% -----------------------------------------------------------------------
function G = aux_create_graph(numNodes, adj_list)
adj_list = adj_list + 1;  % 0-indexed to 1-indexed
G = graph(adj_list(1,:), adj_list(2,:));

missNodes = numNodes - height(G.Nodes);
if missNodes > 0
    G = addnode(G, missNodes);
end

G = addedge(G, 1:numNodes, 1:numNodes);
G = simplify(G, 'keepselfloops');
end
