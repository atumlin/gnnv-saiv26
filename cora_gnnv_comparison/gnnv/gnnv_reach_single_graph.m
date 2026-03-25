function [Ystar, y_nom, true_cls, intermediates] = gnnv_reach_single_graph(model_dir, graph_idx, epsilon)
% GNNV_REACH_SINGLE_GRAPH - Compute output Star for a single graph
%
% Inputs:
%   model_dir  : path to model directory (model_export.json, data_export.json)
%   graph_idx  : 1-indexed into correctly classified set
%   epsilon    : L∞ perturbation radius
%
% Outputs:
%   Ystar        : output Star (C-dimensional)
%   y_nom        : nominal output vector (C x 1)
%   true_cls     : true class label (1-indexed)
%   intermediates: (optional) cell array of ImageStars at each layer boundary

%% Load model
mdl = jsondecode(fileread(fullfile(model_dir, 'model_export.json')));
layers = mdl.layers;
n_layers = length(layers);

%% Load data
data = neuralNetwork.readGNNdata(fullfile(model_dir, 'data_export.json'));
data = data(data{:,'output_label'} == data{:,'target_label'}, :);
n_total = height(data);

if graph_idx > n_total
    error('graph_idx=%d exceeds %d correctly classified graphs', graph_idx, n_total);
end

%% Extract graph data
X_g = double(data{graph_idx, 'input'}{1});  % N x F
n_nodes = size(X_g, 1);
n_feat = size(X_g, 2);
true_cls = double(data{graph_idx, 'target_label'}) + 1;

edge_idx = double(data{graph_idx, 'edge_index'}{1});
Ahat = build_gcn_adjacency(edge_idx, n_nodes);

%% Nominal forward pass
X = X_g';  % (F x N)
H = X;
for i = 1:n_layers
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
y_nom = H(:);

%% Reachability
method = 'approx-star';
n_gen = n_nodes * n_feat;
V = zeros(n_feat, n_nodes, 1, n_gen + 1);
V(:,:,1,1) = X_g';  % center
k = 2;
for j = 1:n_nodes
    for f = 1:n_feat
        V(f, j, 1, k) = 1;
        k = k + 1;
    end
end
C = [eye(n_gen); -eye(n_gen)];
d_vec = epsilon * ones(2*n_gen, 1);
Xstar = ImageStar(V, C, d_vec, -epsilon*ones(n_gen,1), epsilon*ones(n_gen,1));

% Propagate through layers
save_intermediates = (nargout >= 4);
if save_intermediates
    intermediates = cell(n_layers + 1, 1);
    intermediates{1} = Xstar;  % input
end

H_reach = Xstar;
for i = 1:n_layers
    L = layers(i);
    ltype = string(L.type);

    if ltype == "gcn"
        W = double(L.W); b = double(L.b(:));
        H_reach = gconv(H_reach, W, b, Ahat);
        H_reach = apply_act_reach(H_reach, L.act, method);
    elseif ltype == "lin"
        W = double(L.W); b = double(L.b(:));
        H_reach = linear_layer(H_reach, W, b);
        H_reach = apply_act_reach(H_reach, L.act, method);
    elseif ltype == "global_mean_pool"
        H_reach = global_mean_pool(H_reach);
    end

    if save_intermediates
        intermediates{i + 1} = H_reach;
    end
end

if ~save_intermediates
    intermediates = {};
end

% Convert to Star
if isa(H_reach, 'ImageStar')
    Ystar = H_reach.toStar();
else
    Ystar = H_reach;
end
end

%% -----------------------------------------------------------------------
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

%% -----------------------------------------------------------------------
function Z = gconv(X, W, b, Ahat)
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

%% -----------------------------------------------------------------------
function Z = linear_layer(X, W, b)
V = X.V;
[~, n, ~, P] = size(V);
fout = size(W, 1);
Vnew = zeros(fout, n, 1, P);
for q = 1:P
    H = squeeze(V(:,:,1,q));
    Hout = W * H;
    if q == 1
        Vnew(:,:,1,q) = Hout + b;
    else
        Vnew(:,:,1,q) = Hout;
    end
end
Z = ImageStar(Vnew, X.C, X.d, X.pred_lb, X.pred_ub);
end

%% -----------------------------------------------------------------------
function H_pooled = global_mean_pool(H)
V = H.V;
[fh, ~, ~, P] = size(V);
V_pooled = zeros(fh, 1, 1, P);
for q = 1:P
    feat_map = squeeze(V(:,:,1,q));
    V_pooled(:,1,1,q) = mean(feat_map, 2);
end
H_pooled = ImageStar(V_pooled, H.C, H.d, H.pred_lb, H.pred_ub);
end

%% -----------------------------------------------------------------------
function H = apply_act(H, act)
act = string(act);
if act == "tanh"
    H = tanh(H);
elseif act == "relu"
    H = max(H, 0);
end
end

%% -----------------------------------------------------------------------
function H = apply_act_reach(H, act, method)
act = string(act);
if act == "tanh"
    H = tanh_reach_interval(H);
elseif act == "relu"
    relu_layer = ReluLayer();
    H = relu_layer.reach(H, method);
end
end

%% -----------------------------------------------------------------------
function Y = tanh_reach_interval(X)
V = X.V;
[fh, fw, fc, P] = size(V);
n_elem = fh * fw * fc;

center = reshape(V(:,:,:,1), [n_elem, 1]);
if P > 1
    gens = reshape(V(:,:,:,2:end), [n_elem, P-1]);
    lb = X.pred_lb(:);
    ub = X.pred_ub(:);
    alpha_range = max(abs(lb), abs(ub));
    deviation = abs(gens) * alpha_range;
else
    deviation = zeros(n_elem, 1);
end

l = center - deviation;
u = center + deviation;
yl = tanh(l);
yu = tanh(u);

range = u - l;
is_const = (range < 1e-12);

slope = zeros(n_elem, 1);
slope(~is_const) = (yu(~is_const) - yl(~is_const)) ./ range(~is_const);
slope(is_const) = 1 - tanh(center(is_const)).^2;

intercept = yl - slope .* l;

mid = (l + u) / 2;
mid_tanh = tanh(mid);
mid_approx = slope .* mid + intercept;
err_mid = abs(mid_tanh - mid_approx);

q1 = (3*l + u) / 4;
q3 = (l + 3*u) / 4;
err_q1 = abs(tanh(q1) - slope .* q1 - intercept);
err_q3 = abs(tanh(q3) - slope .* q3 - intercept);
err_bound = max(max(err_mid, err_q1), err_q3) * 1.1;

slope_3d = reshape(slope, [fh, fw, fc]);
intercept_3d = reshape(intercept, [fh, fw, fc]);

uncertain = find(~is_const & err_bound > 1e-15);
n_uncertain = length(uncertain);

Vnew = zeros(fh, fw, fc, P + n_uncertain);
for q = 1:P
    Vnew(:,:,:,q) = slope_3d .* V(:,:,:,q);
end
Vnew(:,:,:,1) = Vnew(:,:,:,1) + intercept_3d;

for k = 1:n_uncertain
    idx = uncertain(k);
    [fi, fj, ~] = ind2sub([fh, fw, fc], idx);
    Vnew(fi, fj, 1, P + k) = err_bound(idx);
end

n_old = P - 1;
C_old = X.C;
d_old = X.d;
n_c = size(C_old, 1);

C_new = [C_old, zeros(n_c, n_uncertain);
         zeros(n_uncertain, n_old), eye(n_uncertain);
         zeros(n_uncertain, n_old), -eye(n_uncertain)];
d_new = [d_old; ones(2*n_uncertain, 1)];

pred_lb_new = [X.pred_lb; -ones(n_uncertain, 1)];
pred_ub_new = [X.pred_ub; ones(n_uncertain, 1)];

Y = ImageStar(Vnew, C_new, d_new, pred_lb_new, pred_ub_new);
end
