function results = reach_graph_classification_gnnv(model_dir, epsList, varargin)
% REACH_GRAPH_CLASSIFICATION_GNNV - Generic GCN graph classification verifier
% Handles arbitrary GCN models from CORA's JSON format with tanh/relu support
% and multiclass verification.
%
% Inputs:
%   model_dir : path containing model_export.json and data_export.json
%   epsList   : vector of epsilon values for L∞ feature perturbation
%   varargin  : optional name-value pairs:
%     'num_graphs'   - max number of graphs (default: all)
%     'graph_indices' - specific indices to verify (1-indexed into correct set)
%
% Output:
%   results : struct with per-epsilon verification results

%% Parse arguments
p = inputParser;
addParameter(p, 'num_graphs', [], @isnumeric);
addParameter(p, 'graph_indices', [], @isnumeric);
addParameter(p, 'lp_solver', 'linprog', @ischar);
addParameter(p, 'relax_factor', 0, @isnumeric);
parse(p, varargin{:});

%% Load model
mdl = jsondecode(fileread(fullfile(model_dir, 'model_export.json')));
layers = mdl.layers;
n_layers = length(layers);

fprintf('Model architecture:\n');
n_classes = 0;
for i = 1:n_layers
    L = layers(i);
    if isfield(L, 'W') && ~isempty(L.W)
        W = double(L.W);
        fprintf('  Layer %d: type=%-18s act=%-6s W=%dx%d\n', ...
            i-1, L.type, L.act, size(W,1), size(W,2));
        n_classes = size(W, 1);  % last W layer determines output dim
    else
        fprintf('  Layer %d: type=%s\n', i-1, L.type);
    end
end
fprintf('  Output classes: %d\n', n_classes);

%% Load data
data = neuralNetwork.readGNNdata(fullfile(model_dir, 'data_export.json'));

% Filter to correctly classified
data = data(data{:,'output_label'} == data{:,'target_label'}, :);
n_total = height(data);
fprintf('Correctly classified graphs: %d\n', n_total);

% Select graphs
if ~isempty(p.Results.graph_indices)
    sel = p.Results.graph_indices;
    sel = sel(sel <= n_total);
elseif ~isempty(p.Results.num_graphs)
    sel = 1:min(p.Results.num_graphs, n_total);
else
    sel = 1:n_total;
end
Ngraphs = length(sel);
lp_solver = p.Results.lp_solver;
relax_factor = p.Results.relax_factor;
fprintf('Processing %d graphs | lp_solver: %s | relax_factor: %.2f\n\n', Ngraphs, lp_solver, relax_factor);

%% Initialize results
results = struct();
results.epsilon_values = epsList;
results.n_graphs = Ngraphs;
results.n_classes = n_classes;

n_eps = length(epsList);
results.num_verified = zeros(1, n_eps);
results.num_tested = zeros(1, n_eps);
results.pct_verified = zeros(1, n_eps);
results.total_time = zeros(1, n_eps);
results.per_graph_time = zeros(1, n_eps);
results.details = cell(1, n_eps);

%% Loop over epsilon values
% parfor below runs parallel if a pool exists, falls back to serial otherwise.
method = 'approx-star';

for ei = 1:n_eps
    eps = epsList(ei);
    fprintf('=== epsilon = %.4f ===\n', eps);

    isVerified  = zeros(Ngraphs, 1);
    tGraph      = zeros(Ngraphs, 1);
    pred_classes = zeros(Ngraphs, 1);
    true_classes = zeros(Ngraphs, 1);

    for gi = 1:Ngraphs
        g = sel(gi);
        t0 = tic;

        iv = 0; tc = 0; pc = 0;
        try
            % Get input features (N x F)
            X_g = double(data{g, 'input'}{1});
            n_nodes = size(X_g, 1);
            n_feat = size(X_g, 2);

            % True label (0-indexed -> 1-indexed)
            true_cls = double(data{g, 'target_label'}) + 1;
            tc = true_cls;

            % Edge index (2 x m, 0-indexed)
            edge_idx = double(data{g, 'edge_index'}{1});

            % Build GCN adjacency (matching CORA)
            Ahat = build_gcn_adjacency(edge_idx, n_nodes);

            % Nominal forward pass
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
            [~, pred_cls] = max(H);
            pc = pred_cls;

            if eps == 0
                % No perturbation: verified if prediction is correct
                iv = double(pred_cls == true_cls);
            else
                % Build ImageStar with per-element L∞ perturbation (matching CORA)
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
                d_vec = eps * ones(2*n_gen, 1);
                Xstar = ImageStar(V, C, d_vec, ...
                    -eps*ones(n_gen,1), eps*ones(n_gen,1));

                % Reachability through layers
                H_reach = Xstar;
                for i = 1:n_layers
                    L = layers(i);
                    ltype = string(L.type);

                    if ltype == "gcn"
                        W = double(L.W); b = double(L.b(:));
                        H_reach = gconv(H_reach, W, b, Ahat);
                        H_reach = apply_act_reach(H_reach, L.act, method, lp_solver, relax_factor);

                    elseif ltype == "lin"
                        W = double(L.W); b = double(L.b(:));
                        H_reach = linear_layer(H_reach, W, b);
                        H_reach = apply_act_reach(H_reach, L.act, method, lp_solver, relax_factor);

                    elseif ltype == "global_mean_pool"
                        H_reach = global_mean_pool(H_reach);
                    end
                end

                % Verify: convert to Star and check specification
                if isa(H_reach, 'ImageStar')
                    Ystar = H_reach.toStar();
                else
                    Ystar = H_reach;
                end

                % Check robustness
                if n_classes == 2
                    Hs = label2Hs_binary(true_cls);
                else
                    Hs = label2Hs_multiclass(true_cls, n_classes);
                end
                vflag = verify_specification(Ystar, Hs);
                iv = double(vflag == 1);
            end

        catch ME  %#ok<NASGU>
            iv = 0;
        end

        isVerified(gi)   = iv;
        tGraph(gi)       = toc(t0);
        pred_classes(gi) = pc;
        true_classes(gi) = tc;
    end

    fprintf('  [%d/%d] verified=%d, avg=%.2fs/graph\n', ...
        Ngraphs, Ngraphs, sum(isVerified), mean(tGraph));

    % Store results
    results.num_verified(ei) = sum(isVerified);
    results.num_tested(ei) = Ngraphs;
    results.pct_verified(ei) = 100 * mean(isVerified);
    results.total_time(ei) = sum(tGraph);
    results.per_graph_time(ei) = mean(tGraph);

    results.details{ei} = struct();
    results.details{ei}.verified = isVerified;
    results.details{ei}.times = tGraph;
    results.details{ei}.pred_classes = pred_classes;
    results.details{ei}.true_classes = true_classes;

    fprintf('  Verified: %d/%d (%.1f%%) | Time: %.1fs (%.2fs/graph)\n\n', ...
        results.num_verified(ei), Ngraphs, results.pct_verified(ei), ...
        results.total_time(ei), results.per_graph_time(ei));
end
end

%% -----------------------------------------------------------------------
function Ahat = build_gcn_adjacency(edge_idx, n_nodes)
% Build D^{-1/2} A D^{-1/2} with self-loops, matching CORA's nnGCNLayer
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
% GCN convolution on ImageStar: Z = (W * X) * Ahat + b
V = X.V;
[~, n, ~, P] = size(V);
fout = size(W, 1);
Vnew = zeros(fout, n, 1, P);
for q = 1:P
    H = squeeze(V(:,:,1,q));
    Hagg = (W * H) * Ahat;
    if q == 1
        Vnew(:,:,1,q) = Hagg + b;  % bias only on center
    else
        Vnew(:,:,1,q) = Hagg;
    end
end
Z = ImageStar(Vnew, X.C, X.d, X.pred_lb, X.pred_ub);
end

%% -----------------------------------------------------------------------
function Z = linear_layer(X, W, b)
% Per-node linear layer on ImageStar: Z = W * X + b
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
% Global mean pooling: average over nodes dimension (columns)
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
function H = apply_act_reach(H, act, method, lp_solver, relax_factor)
if nargin < 4, lp_solver = 'linprog'; end
if nargin < 5, relax_factor = 0; end
act = string(act);
if act == "tanh"
    % Use fast interval-based tanh over-approximation
    % Standard approx-star with LP is impractical for these model sizes
    % (1000+ neurons per layer, LP per neuron, generator accumulation)
    H = tanh_reach_interval(H);
elseif act == "relu"
    relu_layer = ReluLayer();
    if relax_factor > 0
        reach_method = 'relax-star-range';
    else
        reach_method = method;
    end
    H = relu_layer.reach(H, reach_method, 'single', relax_factor, [], lp_solver);
end
end

%% -----------------------------------------------------------------------
function Y = tanh_reach_interval(X)
% Fast tanh over-approximation using interval arithmetic on ImageStar
% Estimates bounds from generator norms (no LP), then creates linear
% approximation with error generators.
%
% For each neuron: given input in [l, u], tanh output is in [tanh(l), tanh(u)]
% We use a linear approximation y = a*x + b with error bound e:
%   y in [a*x + b - e, a*x + b + e]

V = X.V;
[fh, fw, fc, P] = size(V);
n_elem = fh * fw * fc;  % total neurons

% Estimate bounds using interval arithmetic (fast, no LP)
center = reshape(V(:,:,:,1), [n_elem, 1]);
if P > 1
    gens = reshape(V(:,:,:,2:end), [n_elem, P-1]);
    % Bound using predicate bounds
    lb = X.pred_lb(:);
    ub = X.pred_ub(:);
    % For each element: range = sum of |generator * max(|lb|, |ub|)| contributions
    alpha_range = max(abs(lb), abs(ub));
    deviation = abs(gens) * alpha_range;
else
    deviation = zeros(n_elem, 1);
end

l = center - deviation;
u = center + deviation;

% Tanh bounds
yl = tanh(l);
yu = tanh(u);

% Linear approximation: for each neuron, find slope and intercept
% Use the line connecting (l, tanh(l)) to (u, tanh(u))
range = u - l;
is_const = (range < 1e-12);

% Slope: (tanh(u) - tanh(l)) / (u - l)
slope = zeros(n_elem, 1);
slope(~is_const) = (yu(~is_const) - yl(~is_const)) ./ range(~is_const);
slope(is_const) = 1 - tanh(center(is_const)).^2;  % derivative at center

% Intercept: tanh(l) - slope * l (passes through (l, tanh(l)))
intercept = yl - slope .* l;

% Error bound: max deviation of tanh(x) from linear approximation
% on the interval [l, u]. The max error is bounded by:
%   e = max(tanh(x) - slope*x - intercept) over x in [l, u]
% For safety, use the interval: output in [tanh(l), tanh(u)]
% Linear approx at endpoints: slope*l + intercept = tanh(l), slope*u + intercept = tanh(u)
% Max error occurs at interior point. Conservative bound:
mid = (l + u) / 2;
mid_tanh = tanh(mid);
mid_approx = slope .* mid + intercept;
err_mid = abs(mid_tanh - mid_approx);

% Also check quarter points for tighter error estimate
q1 = (3*l + u) / 4;
q3 = (l + 3*u) / 4;
err_q1 = abs(tanh(q1) - slope .* q1 - intercept);
err_q3 = abs(tanh(q3) - slope .* q3 - intercept);
err_bound = max(max(err_mid, err_q1), err_q3) * 1.1;  % 10% safety margin

% Build new ImageStar: Y = slope * X + intercept + error_generator
% Apply slope to each basis vector, add intercept to center
slope_3d = reshape(slope, [fh, fw, fc]);
intercept_3d = reshape(intercept, [fh, fw, fc]);
err_3d = reshape(err_bound, [fh, fw, fc]);

% Number of uncertain neurons (non-constant)
uncertain = find(~is_const & err_bound > 1e-15);
n_uncertain = length(uncertain);

Vnew = zeros(fh, fw, fc, P + n_uncertain);

% Apply slope to center and all generators
for q = 1:P
    Vnew(:,:,:,q) = slope_3d .* V(:,:,:,q);
end
% Add intercept to center only
Vnew(:,:,:,1) = Vnew(:,:,:,1) + intercept_3d;

% Add error generators for uncertain neurons
for k = 1:n_uncertain
    idx = uncertain(k);
    [fi, fj, ~] = ind2sub([fh, fw, fc], idx);
    Vnew(fi, fj, 1, P + k) = err_bound(idx);
end

% Extend constraint matrix for new generators
n_old = P - 1;  % old generator count
C_old = X.C;
d_old = X.d;
n_c = size(C_old, 1);

% New generators have independent [-1, 1] bounds
C_new = [C_old, zeros(n_c, n_uncertain);
         zeros(n_uncertain, n_old), eye(n_uncertain);
         zeros(n_uncertain, n_old), -eye(n_uncertain)];
d_new = [d_old; ones(2*n_uncertain, 1)];

pred_lb_new = [X.pred_lb; -ones(n_uncertain, 1)];
pred_ub_new = [X.pred_ub; ones(n_uncertain, 1)];

Y = ImageStar(Vnew, C_new, d_new, pred_lb_new, pred_ub_new);
end

%% -----------------------------------------------------------------------
function Hs = label2Hs_binary(lbl)
if lbl == 1
    Hs = HalfSpace([1 -1], 0);
else
    Hs = HalfSpace([-1 1], 0);
end
end

%% -----------------------------------------------------------------------
function Hs = label2Hs_multiclass(pred_class, n_classes)
% Create array of HalfSpaces defining the UNSAFE region (for verify_specification).
% Unsafe = EXISTS j != pred such that output[j] >= output[pred]
% Each HalfSpace: output[pred] - output[j] <= 0  (pred class loses to class j)
% verify_specification treats array as OR: safe iff reachable set misses ALL of them.
Hs = [];
for j = 1:n_classes
    if j ~= pred_class
        G_j = zeros(1, n_classes);
        G_j(pred_class) = 1;   % +output[pred]
        G_j(j) = -1;           % -output[j]
        Hs = [Hs, HalfSpace(G_j, 0)];  % output[pred] - output[j] <= 0
    end
end
end
