function [Y, y_nom, true_cls] = cora_reach_single_graph_ieee24(model_dir, graph_idx, epsilon)
% CORA_REACH_SINGLE_GRAPH_IEEE24 - Compute output polyZonotope for a single IEEE24 graph
%
% Inputs:
%   model_dir  : path to comparison root (containing data/ subdir)
%   graph_idx  : 1-indexed into common_correct_indices
%   epsilon    : L-inf perturbation radius (node-tied)
%
% Outputs:
%   Y         : output polyZonotope (2-dimensional)
%   y_nom     : nominal output vector (2 x 1)
%   true_cls  : true class label (1=stable, 2=unstable)

%% Load model
model_json = fullfile(model_dir, 'data', 'ieee24_cora_cascading_model_export.json');
nn = neuralNetwork.readGNNetwork(model_json);

%% Load data
data_json = fullfile(model_dir, 'data', 'ieee24_cora_cascading_data_export.json');
data = aux_convert_matrix_to_table(data_json);

%% Map graph_idx via common_correct_indices
idx_file = fullfile(model_dir, 'data', 'common_graph_indices.mat');
idx_data = load(idx_file, 'common_correct_indices');
raw_idx = idx_data.common_correct_indices(graph_idx);

%% Extract graph data
Xorg = data.input{raw_idx};          % [24 x 3]
y_ref = data.output{raw_idx};        % [2 x 1]
true_cls = data.target_label(raw_idx) + 1;  % 1-based

[nodes, feats] = size(Xorg);
x_vec = Xorg(:);  % (nodes*feats x 1)

%% Build graph (hardcoded IEEE24 topology)
E0 = aux_ieee24_edges();
G = aux_create_graph(nodes, E0);

%% Nominal forward pass
nn.resetGNN();
options.nn = struct('graph', G);
y_nom = nn.evaluate(x_vec, options);

%% Reachability
nn.resetGNN();
options.nn = struct();
options.nn.graph = G;
options.nn.num_generators = 10000;

if epsilon == 0
    X = polyZonotope(x_vec);
else
    % Node-tied L-inf: one generator per node, shared across features
    Ggen = zeros(nodes * feats, nodes);
    for p = 1:nodes
        rows = (p - 1) * feats + (1:feats);
        Ggen(rows, p) = 1;
    end
    X = compact(polyZonotope(x_vec, epsilon * Ggen));
end

Y = nn.evaluate(X, options);
nn.resetGNN();
end


%% -----------------------------------------------------------------------
function E0 = aux_ieee24_edges()
    E0 = [
        0,1; 0,2; 0,4; 1,3; 1,5; 2,8; 2,23; 3,8; 4,9; 5,9;
        6,7; 7,8; 7,9; 8,10; 8,11; 9,10; 9,11; 10,12; 10,13; 11,12;
        11,22; 12,22; 13,15; 14,15; 14,20; 14,20; 14,23; 15,16; 15,18; 16,17;
        16,21; 17,20; 17,20; 18,19; 18,19; 19,22; 19,22; 20,21
    ]';
end


%% -----------------------------------------------------------------------
function G = aux_create_graph(numNodes, adj_0based)
    E = adj_0based + 1;
    src = E(1,:);
    dst = E(2,:);
    src_ud = [src, dst, 1:numNodes];
    dst_ud = [dst, src, 1:numNodes];
    w = ones(1, numel(src_ud));
    A = sparse(src_ud, dst_ud, w, numNodes, numNodes);
    G = graph(A);
end


%% -----------------------------------------------------------------------
function data = aux_convert_matrix_to_table(data_json)
    jd = jsondecode(fileread(data_json));
    headers = jd{1}; columns = jd{2};
    H = containers.Map(headers, 1:numel(headers));

    inputs        = columns{H('input')};
    outputs       = columns{H('output')};
    output_labels = columns{H('output_label')};
    target_labels = columns{H('target_label')};

    if ndims(inputs) == 3
        N = size(inputs, 1);
    elseif ismatrix(inputs) && ~isvector(inputs)
        N = size(inputs, 1);
        Nfeat = 3;
        Nnodes = size(inputs, 2) / 3;
    else
        error('Unexpected input format');
    end

    if isnumeric(outputs) && size(outputs,1) < size(outputs,2)
        outputs = outputs.';
    end

    data = table();
    for i = 1:N
        if ndims(inputs) == 3
            Xi = squeeze(inputs(i,:,:));
        else
            Xi = reshape(inputs(i,:), Nfeat, Nnodes).';
        end
        data.input{i}        = Xi;
        data.output{i}       = outputs(i,:)';
        data.output_label(i) = double(output_labels(i));
        data.target_label(i) = double(target_labels(i));
    end
end
