function [Ystar, y_nom, true_cls] = gnnv_reach_single_graph_ieee24(model_dir, graph_idx, epsilon)
% GNNV_REACH_SINGLE_GRAPH_IEEE24 - Compute output Star for a single IEEE24 graph
%
% Inputs:
%   model_dir  : path to comparison root (containing data/ subdir)
%   graph_idx  : 1-indexed into common_correct_indices
%   epsilon    : L-inf perturbation radius (node-tied)
%
% Outputs:
%   Ystar     : output Star (2-dimensional)
%   y_nom     : nominal output vector (2 x 1)
%   true_cls  : true class label (1=stable, 2=unstable)

%% Load model
model_json = fullfile(model_dir, 'data', 'ieee24_cascading_model_export.json');
mdl = jsondecode(fileread(model_json));
layers = mdl.layers;

W1 = double(layers(1).W); b1 = double(layers(1).b(:));
W2 = double(layers(2).W); b2 = double(layers(2).b(:));
W3 = double(layers(3).W); b3 = double(layers(3).b(:));
W_out = double(layers(4).W); b_out = double(layers(4).b(:));

%% Load data
data_json = fullfile(model_dir, 'data', 'ieee24_cascading_data_export.json');
tbl = neuralNetwork.readGNNdata(data_json);
X_all = tbl.input{1};  % N x 24 x 3

Traw = tbl.target_label{1};
if iscell(Traw), Traw = cell2mat(Traw); end
Traw = double(Traw);
if size(Traw,2) == 1
    y_all = 1 + (Traw(:) > 0.5);
elseif size(Traw,2) == 2
    [~, y_all] = max(Traw, [], 2);
else
    error('Unexpected target_label shape');
end

%% Map graph_idx via common_correct_indices
idx_file = fullfile(model_dir, 'data', 'common_graph_indices.mat');
idx_data = load(idx_file, 'common_correct_indices');
raw_idx = idx_data.common_correct_indices(graph_idx);

%% Extract graph data
X_g = squeeze(X_all(raw_idx, :, :));  % 24 x 3
true_cls = y_all(raw_idx);
n_nodes = size(X_g, 1);
n_feat = size(X_g, 2);

%% Build normalized adjacency
Ahat = build_adjacency();

%% Nominal forward pass
H = W1 * X_g' * Ahat + b1;
H = max(0, H);
H = W2 * H * Ahat + b2;
H = max(0, H);
H = W3 * H * Ahat + b3;
hpool = mean(H, 2);
y_nom = W_out * hpool + b_out;

%% Reachability
if epsilon == 0
    Ystar = Star(y_nom, zeros(2, 0), [], []);
    return;
end

% Node-tied ImageStar: one generator per node
V = zeros(n_feat, n_nodes, 1, n_nodes + 1);
V(:,:,1,1) = X_g.';
for p = 1:n_nodes
    V(:, p, 1, p + 1) = 1;
end
C = [eye(n_nodes); -eye(n_nodes)];
d = epsilon * ones(2 * n_nodes, 1);
Xstar = ImageStar(V, C, d, -epsilon * ones(n_nodes, 1), epsilon * ones(n_nodes, 1));

% Layer-by-layer forward
relu = ReluLayer();
method = 'approx-star';

H1 = gconv_ieee24(Xstar, W1, b1, Ahat);
H1 = relu.reach(H1, method);

H2 = gconv_ieee24(H1, W2, b2, Ahat);
H2 = relu.reach(H2, method);

H3 = gconv_ieee24(H2, W3, b3, Ahat);

% Global mean pooling
V3 = H3.V;
[~, ~, ~, n_basis] = size(V3);
n_hidden = size(W_out, 2);
V_pooled = zeros(n_hidden, 1, 1, n_basis);
for i = 1:n_basis
    feat_map = squeeze(V3(:, :, 1, i));
    V_pooled(:, 1, 1, i) = mean(feat_map, 2);
end
H_pooled = ImageStar(V_pooled, H3.C, H3.d, H3.pred_lb, H3.pred_ub);

% Final linear layer
H_pooled_star = H_pooled.toStar();
Ystar = H_pooled_star.affineMap(W_out, b_out);

if isa(Ystar, 'ImageStar')
    Ystar = Ystar.toStar();
end
end


%% -----------------------------------------------------------------------
function Ahat = build_adjacency()
    n_nodes = 24;
    E_template = [
        0,1; 0,2; 0,4; 1,3; 1,5; 2,8; 2,23; 3,8; 4,9; 5,9;
        6,7; 7,8; 7,9; 8,10; 8,11; 9,10; 9,11; 10,12; 10,13; 11,12;
        11,22; 12,22; 13,15; 14,15; 14,20; 14,20; 14,23; 15,16; 15,18; 16,17;
        16,21; 17,20; 17,20; 18,19; 18,19; 19,22; 19,22; 20,21
    ]';
    E = E_template + 1;
    src = E(1,:); dst = E(2,:);
    src_ud = [src, dst, 1:n_nodes];
    dst_ud = [dst, src, 1:n_nodes];
    w = ones(1, numel(src_ud));
    A = full(sparse(src_ud, dst_ud, w, n_nodes, n_nodes));
    D_inv_sqrt = diag(1 ./ sqrt(sum(A, 2)));
    Ahat = D_inv_sqrt * A * D_inv_sqrt;
end


%% -----------------------------------------------------------------------
function Z = gconv_ieee24(X, W, b, Ahat)
    V = X.V;
    [~, n, ~, P] = size(V);
    fout = size(W, 1);
    Vnew = zeros(fout, n, 1, P);
    for q = 1:P
        H = squeeze(V(:,:,1,q));
        Hagg = (W * H) * Ahat;
        if q == 1
            Vnew(:,:,1,q) = Hagg + b;
        else
            Vnew(:,:,1,q) = Hagg;
        end
    end
    Z = ImageStar(Vnew, X.C, X.d, X.pred_lb, X.pred_ub);
end
