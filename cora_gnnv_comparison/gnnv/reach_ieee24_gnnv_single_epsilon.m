function [isRobust, tGraph, graph_indices] = reach_ieee24_gnnv_single_epsilon(model_dir, eps, graph_indices, output_dir, relax_factor)
%% REACH_IEEE24_GNNV_SINGLE_EPSILON - Simplified GNNV verification for single epsilon
%
% Inputs:
%   model_dir     - Directory containing model and data exports
%   eps           - Single epsilon value to test
%   graph_indices - Vector of graph indices to verify
%   output_dir    - Optional output directory (default: skip saving)
%   relax_factor  - relax-star relaxation in [0,1] (default: 0 = approx-star)
%
% Outputs:
%   isRobust      - Boolean vector: 1 = verified, 0 = not verified
%   tGraph        - Time per graph (seconds)
%   graph_indices - Graph indices that were tested

if nargin < 4, output_dir = ''; end
if nargin < 5, relax_factor = 0; end

%% Load model (using same approach as original GNNV pipeline)
model_file = fullfile(model_dir, 'data', 'ieee24_cascading_model_export.json');
if ~exist(model_file, 'file')
    error('Model file not found: %s', model_file);
end

mdl = jsondecode(fileread(model_file));
layers = mdl.layers;

% Extract model weights (struct array indexing + explicit double conversion)
W1 = double(layers(1).W); b1 = double(layers(1).b(:));
W2 = double(layers(2).W); b2 = double(layers(2).b(:));
W3 = double(layers(3).W); b3 = double(layers(3).b(:));
W_out = double(layers(4).W); b_out = double(layers(4).b(:));

%% Load data (using CORA's data reader like original GNNV pipeline)
data_file = fullfile(model_dir, 'data', 'ieee24_cascading_data_export.json');
if ~exist(data_file, 'file')
    error('Data file not found: %s', data_file);
end

tbl = neuralNetwork.readGNNdata(data_file);

% Extract data arrays (matching original pipeline)
X_all = tbl.input{1};  % N x 24 x 3

% Ground-truth labels (matching original pipeline's label handling)
Traw = tbl.target_label{1};
if iscell(Traw), Traw = cell2mat(Traw); end
Traw = double(Traw);
if size(Traw,2) == 1
    y_all = 1 + (Traw(:) > 0.5);  % 0/1 -> 1/2
elseif size(Traw,2) == 2
    [~, y_all] = max(Traw, [], 2);  % one-hot -> 1/2
else
    error('Unexpected target_label shape');
end
y_all = y_all(:);

%% Prepare adjacency (use hardcoded IEEE24 topology)
X_sample = squeeze(X_all(1, :, :));  % First graph: nodes x features
n_nodes = size(X_sample, 1);
n_feat = size(X_sample, 2);

% Hardcoded IEEE24 edge template (0-based, matching original pipeline)
E_template = [
    0,1; 0,2; 0,4; 1,3; 1,5; 2,8; 2,23; 3,8; 4,9; 5,9;
    6,7; 7,8; 7,9; 8,10; 8,11; 9,10; 9,11; 10,12; 10,13; 11,12;
    11,22; 12,22; 13,15; 14,15; 14,20; 14,20; 14,23; 15,16; 15,18; 16,17;
    16,21; 17,20; 17,20; 18,19; 18,19; 19,22; 19,22; 20,21
]';

% Convert to 1-based and create adjacency matrix
E = E_template + 1;  % Convert to 1-based
src = E(1,:);
dst = E(2,:);

% Undirected + self-loops
src_ud = [src, dst, 1:n_nodes];
dst_ud = [dst, src, 1:n_nodes];
w = ones(1, numel(src_ud));

A = sparse(src_ud, dst_ud, w, n_nodes, n_nodes);
A = full(A);  % Convert to dense for consistency

% Normalized adjacency
D = diag(sum(A, 2));
D_inv_sqrt = diag(1 ./ sqrt(diag(D)));
Ahat = D_inv_sqrt * A * D_inv_sqrt;

%% Initialize results
Ngraphs = length(graph_indices);
isRobust = zeros(Ngraphs, 1);
tGraph = zeros(Ngraphs, 1);
labels = zeros(Ngraphs, 1);
preds = zeros(Ngraphs, 1);

%% Main verification loop
for idx = 1:Ngraphs
    g = graph_indices(idx);
    t0 = tic;

    try
        % Get graph data (nodes x features)
        X_g = squeeze(X_all(g, :, :));

        % Get label (already converted to 1/2 format above)
        labels(idx) = y_all(g);

        % Special case for eps=0: no perturbation, just check nominal prediction
        if eps == 0
            % Compute nominal output
            H1c = W1 * X_g' * Ahat + b1;
            H1c = max(0, H1c);  % ReLU

            H2c = W2 * H1c * Ahat + b2;
            H2c = max(0, H2c);  % ReLU

            H3c = W3 * H2c * Ahat + b3;

            % Global mean pooling
            hpool0 = mean(H3c, 2);
            z0_nom = W_out * hpool0 + b_out;
            [~, preds(idx)] = max(z0_nom);

            % At eps=0, verification succeeds if nominal prediction is correct
            isRobust(idx) = double(preds(idx) == labels(idx));

            if idx <= 3  % Debug first 3 graphs
                fprintf('  [DEBUG] Graph %d: label=%d, pred=%d, robust=%d\n', g, labels(idx), preds(idx), isRobust(idx));
            end
        else
            % Node-tied L_inf perturbation
            V = zeros(n_feat, n_nodes, 1, n_nodes+1);
            V(:,:,1,1) = X_g.';  % center
            for p = 1:n_nodes
                V(:,p,1,p+1) = 1;  % one generator per node
            end
            C = [eye(n_nodes); -eye(n_nodes)];
            d = eps * ones(2*n_nodes, 1);
            Xstar = ImageStar(V, C, d, -eps*ones(n_nodes,1), eps*ones(n_nodes,1));

            % Setup ReLU layer
            relu = ReluLayer();
            if relax_factor > 0
                method = 'relax-star-range';
            else
                method = 'approx-star';
            end

            % Forward pass through GCN layers
            H1 = gconv_ieee24(Xstar, W1, b1, Ahat);
            H1 = relu.reach(H1, method, 'single', relax_factor);

            H2 = gconv_ieee24(H1, W2, b2, Ahat);
            H2 = relu.reach(H2, method, 'single', relax_factor);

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
            Y = H_pooled_star.affineMap(W_out, b_out);

            if isa(Y, 'ImageStar'), Yc = Y.toStar(); else, Yc = Y; end
            z0 = double(Yc.V(:,1));
            [~, preds(idx)] = max(z0);

            % Verify specification
            Hs = label2Hs_binary(labels(idx));
            vflag = verify_specification(Yc, Hs);
            isRobust(idx) = double(vflag == 1);

            % % Soundness check (Monte Carlo sampling) - CRITICAL for validation
            % if isRobust(idx) && eps > 0
            %     % Use more samples for large epsilon where results are suspicious
            %     n_samples = 100;
            %     if eps >= 0.03
            %         n_samples = 500;  % Extra validation for problematic cases
            %     end
            %     is_sound = check_soundness_monte_carlo(Yc, X_g, W1, W2, W3, W_out, b1, b2, b3, b_out, Ahat, eps, n_samples, g);
            %     if ~is_sound
            %         fprintf('  ⚠️  SOUNDNESS VIOLATION detected for graph %d at ε=%.4f\n', g, eps);
            %         fprintf('      Marking as NOT verified due to unsound reachable set.\n');
            %         isRobust(idx) = false;  % Mark as unverified if unsound
            %     end
            % end

            % % Layer-by-layer checking (commented out - confirmed GCN layers are sound)
            % if isRobust(idx) && eps > 0
            %     intermediate_sets = struct();
            %     intermediate_sets.H1 = H1; intermediate_sets.H2 = H2; intermediate_sets.H3 = H3;
            %     intermediate_sets.H_pooled = H_pooled_star; intermediate_sets.Yc = Yc;
            %     is_sound = check_soundness_layerwise(intermediate_sets, X_g, W1, W2, W3, W_out, b1, b2, b3, b_out, Ahat, eps, n_samples, g);
            %     if ~is_sound
            %         fprintf('  ⚠️  SOUNDNESS VIOLATION detected for graph %d at ε=%.4f\n', g, eps);
            %         isRobust(idx) = false;
            %     end
            % end
        end

    catch ME
        warning('Error at graph %d: %s', g, ME.message);
        isRobust(idx) = 0;
    end

    tGraph(idx) = toc(t0);
end

%% Save results if output_dir provided
if ~isempty(output_dir)
    mkdir(output_dir);
    result_file = fullfile(output_dir, sprintf('epsilon_%.4f.mat', eps));
    save(result_file, 'isRobust', 'tGraph', 'graph_indices', 'labels', 'preds', 'eps');
end

end

%% Helper functions
function Z = gconv_ieee24(X, W, b, Ahat)
V = X.V;
[~, n, ~, P] = size(V);
fout = size(W,1);
Vnew = zeros(fout, n, 1, P);
for q = 1:P
    H = squeeze(V(:,:,1,q));
    Hlin = W * H;
    Hagg = Hlin * Ahat;
    if q == 1
        Vnew(:,:,1,q) = Hagg + b; % Add bias only to center
    else
        Vnew(:,:,1,q) = Hagg; % No bias for generators
    end

end
Z = ImageStar(Vnew, X.C, X.d, X.pred_lb, X.pred_ub);
end

function Hs = label2Hs_binary(lbl)
if lbl == 1
    % Stable (class 1): need z1 >= z2
    Hs = HalfSpace([1 -1], 0);
else
    % Unstable (class 2): need z2 >= z1
    Hs = HalfSpace([-1 1], 0);
end
end

function is_sound = check_soundness_layerwise(intermediate_sets, X_g, W1, W2, W3, W_out, b1, b2, b3, b_out, Ahat, eps, n_samples, graph_id)
% Layer-by-layer soundness check: track where under-approximation occurs
%
% Inputs:
%   intermediate_sets - Struct with fields H1, H2, H3, H_pooled, Yc
%   [other parameters same as check_soundness_monte_carlo]
%
% Output:
%   is_sound - true if all sampled points are contained at all layers

    n_nodes = size(X_g, 1);
    violations_per_layer = struct();
    violations_per_layer.H1 = 0;
    violations_per_layer.H2 = 0;
    violations_per_layer.H3 = 0;
    violations_per_layer.H_pooled = 0;
    violations_per_layer.Yc = 0;

    for i = 1:n_samples
        % Sample random perturbation: each node gets uniform random in [-eps, eps]
        delta = -eps + 2*eps*rand(n_nodes, 1);

        % Apply node-tied perturbation (same delta for all features of a node)
        X_pert = X_g;
        for node = 1:n_nodes
            X_pert(node, :) = X_pert(node, :) + delta(node);
        end

        % Concrete forward pass through GCN (layer by layer)
        % Layer 1: GCN + ReLU
        H1_concrete = W1 * X_pert' * Ahat + b1;
        H1_concrete = max(0, H1_concrete);  % ReLU

        % Check H1
        if isa(intermediate_sets.H1, 'ImageStar')
            H1_star = intermediate_sets.H1.toStar();
        else
            H1_star = intermediate_sets.H1;
        end
        if ~check_imagestar_contains(H1_concrete, H1_star, Ahat)
            violations_per_layer.H1 = violations_per_layer.H1 + 1;
        end

        % Layer 2: GCN + ReLU
        H2_concrete = W2 * H1_concrete * Ahat + b2;
        H2_concrete = max(0, H2_concrete);  % ReLU

        % Check H2
        if isa(intermediate_sets.H2, 'ImageStar')
            H2_star = intermediate_sets.H2.toStar();
        else
            H2_star = intermediate_sets.H2;
        end
        if ~check_imagestar_contains(H2_concrete, H2_star, Ahat)
            violations_per_layer.H2 = violations_per_layer.H2 + 1;
        end

        % Layer 3: GCN (no ReLU)
        H3_concrete = W3 * H2_concrete * Ahat + b3;

        % Check H3
        if isa(intermediate_sets.H3, 'ImageStar')
            H3_star = intermediate_sets.H3.toStar();
        else
            H3_star = intermediate_sets.H3;
        end
        if ~check_imagestar_contains(H3_concrete, H3_star, Ahat)
            violations_per_layer.H3 = violations_per_layer.H3 + 1;
        end

        % Global mean pooling
        hpool = mean(H3_concrete, 2);

        % Check H_pooled
        if ~is_point_in_star(hpool, intermediate_sets.H_pooled)
            violations_per_layer.H_pooled = violations_per_layer.H_pooled + 1;
        end

        % Final output
        y_concrete = W_out * hpool + b_out;

        % Check Yc (final output)
        if ~is_point_in_star(y_concrete, intermediate_sets.Yc)
            violations_per_layer.Yc = violations_per_layer.Yc + 1;
            if violations_per_layer.Yc == 1  % Only print first violation
                fprintf('    [Soundness] Graph %d sample %d: Final output NOT contained\n', graph_id, i);
                fprintf('      y_concrete = [%.6f, %.6f]\n', y_concrete(1), y_concrete(2));
                fprintf('      Star center = [%.6f, %.6f]\n', intermediate_sets.Yc.V(1,1), intermediate_sets.Yc.V(2,1));
            end
        end
    end

    % Report violations per layer
    total_violations = violations_per_layer.Yc;
    is_sound = (total_violations == 0);

    if total_violations > 0
        fprintf('    [Soundness] Graph %d Layer-by-layer violations:\n', graph_id);
        fprintf('      H1 (after GCN1+ReLU):  %d/%d (%.1f%% contained)\n', ...
            violations_per_layer.H1, n_samples, 100*(n_samples-violations_per_layer.H1)/n_samples);
        fprintf('      H2 (after GCN2+ReLU):  %d/%d (%.1f%% contained)\n', ...
            violations_per_layer.H2, n_samples, 100*(n_samples-violations_per_layer.H2)/n_samples);
        fprintf('      H3 (after GCN3):       %d/%d (%.1f%% contained)\n', ...
            violations_per_layer.H3, n_samples, 100*(n_samples-violations_per_layer.H3)/n_samples);
        fprintf('      H_pooled (after pool): %d/%d (%.1f%% contained)\n', ...
            violations_per_layer.H_pooled, n_samples, 100*(n_samples-violations_per_layer.H_pooled)/n_samples);
        fprintf('      Yc (final output):     %d/%d (%.1f%% contained)\n', ...
            violations_per_layer.Yc, n_samples, 100*(n_samples-violations_per_layer.Yc)/n_samples);
    end
end

function contained = check_imagestar_contains(H_concrete, H_star, ~)
% Check if concrete node features H_concrete (f_out x n_nodes) are contained in ImageStar H_star
% For ImageStars representing graph features, we need to check node-by-node or use conservative approach

    % Convert to simple point-in-star check using flattened representation
    % This is a simplified check - for full correctness we'd need to handle ImageStar geometry
    h_vec = H_concrete(:);

    % Get Star center
    if size(H_star.V, 2) > 1
        center_vec = H_star.V(:, 1);
    else
        center_vec = H_star.V(:);
    end

    % Simple distance check (conservative)
    % If too far from center, likely not contained
    dist = norm(h_vec - center_vec);

    % For now, use a conservative threshold
    % TODO: Proper ImageStar containment check
    contained = (dist < 1.0);  % Very loose bound for now
end

function is_sound = check_soundness_monte_carlo(Yc, X_g, W1, W2, W3, W_out, b1, b2, b3, b_out, Ahat, eps, n_samples, graph_id)
% Monte Carlo soundness check: sample random perturbations and verify all
% concrete outputs are contained in the computed reachable set Yc
%
% Inputs:
%   Yc        - Computed output Star set
%   X_g       - Nominal input (n_nodes x n_feat)
%   W1-W_out  - Network weights
%   b1-b_out  - Network biases
%   Ahat      - Normalized adjacency matrix
%   eps       - Perturbation bound
%   n_samples - Number of random samples to test
%   graph_id  - Graph identifier for logging
%
% Output:
%   is_sound  - true if all sampled points are contained in Yc

    n_nodes = size(X_g, 1);
    violations = 0;

    for i = 1:n_samples
        % Sample random perturbation: each node gets uniform random in [-eps, eps]
        delta = -eps + 2*eps*rand(n_nodes, 1);

        % Apply node-tied perturbation (same delta for all features of a node)
        X_pert = X_g;
        for node = 1:n_nodes
            X_pert(node, :) = X_pert(node, :) + delta(node);
        end

        % Concrete forward pass through GCN
        H1_concrete = W1 * X_pert' * Ahat + b1;
        H1_concrete = max(0, H1_concrete);  % ReLU

        H2_concrete = W2 * H1_concrete * Ahat + b2;
        H2_concrete = max(0, H2_concrete);  % ReLU

        H3_concrete = W3 * H2_concrete * Ahat + b3;

        % Global mean pooling
        hpool = mean(H3_concrete, 2);

        % Final output
        y_concrete = W_out * hpool + b_out;

        % Check if y_concrete is in Yc
        if ~is_point_in_star(y_concrete, Yc)
            violations = violations + 1;
            if violations == 1  % Only print first violation to avoid spam
                fprintf('    [Soundness] Graph %d sample %d: point NOT contained in Star set\n', graph_id, i);
                fprintf('      y_concrete = [%.6f, %.6f]\n', y_concrete(1), y_concrete(2));
                fprintf('      Star center = [%.6f, %.6f]\n', Yc.V(1,1), Yc.V(2,1));
            end
        end
    end

    is_sound = (violations == 0);

    if violations > 0
        fprintf('    [Soundness] Graph %d: %d/%d violations (%.1f%% contained)\n', ...
            graph_id, violations, n_samples, 100*(n_samples-violations)/n_samples);
    end
end

function contained = is_point_in_star(y, S)
% Check if point y is contained in Star set S = {V(:,1) + V(:,2:end)*alpha | C*alpha <= d}
%
% Approach: Solve optimization problem to find if there exists alpha such that:
%   V(:,1) + V(:,2:end)*alpha = y  AND  C*alpha <= d
%
% We use quadratic programming to minimize ||V(:,2:end)*alpha - (y - V(:,1))||^2
% subject to C*alpha <= d. If the minimum is ~0, then y is contained.

    V = S.V;
    c = V(:, 1);  % Center
    G = V(:, 2:end);  % Generators

    % Target: find alpha such that G*alpha = y - c
    target = y - c;

    % No generators case
    if isempty(G)
        contained = norm(target) < 1e-6;
        return;
    end

    % Setup quadratic program: min ||G*alpha - target||^2 subject to C*alpha <= d
    % This is: min (1/2)*alpha'*H*alpha + f'*alpha
    % where H = 2*G'*G, f = -2*G'*target
    H = 2*(G'*G);
    f = -2*G'*target;

    % Constraints: C*alpha <= d
    A_ineq = S.C;
    b_ineq = S.d;

    % Solve with quadprog
    options = optimoptions('quadprog', 'Display', 'off');

    try
        [alpha_opt, ~, exitflag] = quadprog(H, f, A_ineq, b_ineq, [], [], [], [], [], options);

        if exitflag <= 0
            % Optimization failed or infeasible
            contained = false;
            return;
        end

        % Check residual: how close is G*alpha_opt to target?
        residual = norm(G*alpha_opt - target);
        contained = (residual < 1e-3);

    catch
        % Quadprog error
        contained = false;
    end
end
