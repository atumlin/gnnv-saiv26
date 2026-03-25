function [res, evResult] = cora_ieee_eval(NUM_CHECKS, MODEL, DELTA, PERT_EDGES, DO_ENUM, VERBOSE, GRAPH_INDICES)
% CORA_IEEE_EVAL - CORA verification for IEEE24 cascading failure GNN
%
% Inputs:
%   NUM_CHECKS    : number of graphs to verify (default: 10)
%   MODEL         : path to directory containing data/ subdir with model/data JSON
%   DELTA         : L-inf perturbation radius (default: 0.01)
%   PERT_EDGES    : number of edges to perturb (default: 0, unused)
%   DO_ENUM       : unused (default: false)
%   VERBOSE       : print extra diagnostics (default: false)
%   GRAPH_INDICES : specific graph indices to verify (default: [])

if nargin < 1 || isempty(NUM_CHECKS), NUM_CHECKS = 10; end
if nargin < 2 || isempty(MODEL), error('MODEL directory required'); end
if nargin < 3 || isempty(DELTA), DELTA = 0.01; end
if nargin < 4 || isempty(PERT_EDGES), PERT_EDGES = 0; end
if nargin < 5 || isempty(DO_ENUM), DO_ENUM = false; end
if nargin < 6 || isempty(VERBOSE), VERBOSE = false; end
if nargin < 7, GRAPH_INDICES = []; end

% -------------------------------------------------------------------------
% defaults
sanity_tol = 5e-2;   % tolerance for numeric forward vs exported logits

dateStr = datestr(datetime());
seed0 = randi(10^6, 1); 
rng(seed0);
if VERBOSE, fprintf('Seed: %d\n', seed0); end

% clear any leftovers
if exist('margins_at_zero','var'); clear margins_at_zero; end

% -------------------------------------------------------------------------
% load model + data (no edge_index used anywhere)
[nn, data, meta] = aux_load_ieee_flexible(MODEL);

% normalize labels to numeric columns
for col = ["output_label","target_label"]
    v = data.(col);
    if iscell(v), v = cellfun(@(x) double(x(1)), v); else, v = double(v); end
    data.(col) = v(:);
end

MAX_RUNS   = height(data);

% Select graphs: use GRAPH_INDICES if provided, otherwise first NUM_CHECKS
if ~isempty(GRAPH_INDICES)
    % Use specific graph indices for fair comparison
    idx = GRAPH_INDICES;
    idx = idx(idx <= MAX_RUNS);  % clamp to available data
    NUM_CHECKS = length(idx);
    fprintf('Using %d specific graph indices for verification\n', NUM_CHECKS);
else
    % Default: use first NUM_CHECKS graphs
    NUM_CHECKS = min(NUM_CHECKS, MAX_RUNS);
    idx = 1:NUM_CHECKS;
end
data = data(idx, :);

% feature scale — see absolute size of DELTA
feat_min = zeros(NUM_CHECKS,1);
feat_max = zeros(NUM_CHECKS,1);
feat_std = zeros(NUM_CHECKS,1);
for ii = 1:NUM_CHECKS
    Xi = data.input{ii};
    feat_min(ii) = min(Xi(:));
    feat_max(ii) = max(Xi(:));
    feat_std(ii) = std(Xi(:));
end
fprintf('[scale] %s | nodes=%d, feat/node=%d\n', meta.dataset_tag, size(data.input{1},1), size(data.input{1},2));
fprintf('[scale] DELTA=%.4g | feature: min=%.3g max=%.3g median(std)=%.3g\n', ...
    DELTA, min(feat_min), max(feat_max), median(feat_std));

% -------------------------------------------------------------------------
% result storage
resvec            = false(1, NUM_CHECKS);
resVerifiedSet    = false(1, NUM_CHECKS);
resViolated       = false(1, NUM_CHECKS);
timeSet           = nan(1, NUM_CHECKS);
numNodes          = nan(1, NUM_CHECKS);
numEdges          = nan(1, NUM_CHECKS);
margins_at_zero   = [];
counterSuccessful = 1;
counterFailed     = 0;
MEs               = {};
failedIdx         = []; 

% -------------------------------------------------------------------------
% main loop
for k = 1:NUM_CHECKS
    try
        [nn_red, G, x_vec, y_ref, target_label] = aux_constructGraph_ieee(data, k, nn);
        Xi = data.input{k};  % [nodes x feats]
        [nodes, feats] = size(Xi);

        nn_red.resetGNN();
        options.nn = struct('graph', G);
        y_pred = nn_red.evaluate(x_vec, options);
        numNodes(k) = G.numnodes; 
        numEdges(k) = G.numedges;

        % numeric forward (sanity vs exported logits)
        resvec(k) = compareMatrices(y_pred, y_ref, sanity_tol);

        % collect margin at Δ=0
        if DELTA == 0
            cls = numel(y_pred);
            others = setdiff(1:cls, target_label);
            margins_at_zero(end+1,1) = y_pred(target_label) - max(y_pred(others)); %#ok<AGROW>
        end

        % node-tied L_inf box: one generator per NODE (shared across all its features)
       if DELTA == 0
            X = polyZonotope(x_vec);
        else
            % Node-tied L_inf box: one generator per NODE
            Ggen = zeros(nodes*feats, nodes);  % DENSE
            for p = 1:nodes
                rows = (p-1)*feats + (1:feats);
                Ggen(rows, p) = 1;
            end
            X = compact(polyZonotope(x_vec, DELTA * Ggen));
        end
        
        nn_red.resetGNN();
        options.nn = struct();
        options.nn.graph = G;
        options.nn.num_generators = 10000;

        t0 = tic;
        Y  = nn_red.evaluate(X, options);
        resVerifiedSet(k) = aux_isVerified(Y, target_label);
        timeSet(k)        = toc(t0);

        counterSuccessful = counterSuccessful + 1;
    catch ME
        counterFailed = counterFailed + 1;
        MEs{end+1}    = ME;
        failedIdx(end+1) = k;
        fprintf('  [Sample %d] FAILED: %s\n', k, ME.message);
    end
end

% -------------------------------------------------------------------------
% diagnostics
ok_sanity = mean(resvec(~isnan(resvec)));
if VERBOSE
    fprintf('Sanity check (forward==export, tol=%.1e): %.2f\n', sanity_tol, ok_sanity);
    fprintf('Graph sizes: nodes min/med/max = %d / %d / %d, edges min/med/max = %d / %d / %d\n', ...
        min(numNodes), median(numNodes), max(numNodes), ...
        min(numEdges), median(numEdges), max(numEdges));

    if ~isempty(margins_at_zero)
        q = quantile(margins_at_zero, [0 .05 .25 .5 .75 .95 1]);
        fprintf('[margins Δ=0] min=%.4g  p05=%.4g  p25=%.4g  p50=%.4g  p75=%.4g  p95=%.4g  max=%.4g\n', q);
        fprintf('[margins Δ=0] nonpositive = %d / %d\n', sum(margins_at_zero<=0), numel(margins_at_zero));
    end
end

% gather results
evResult = struct;
evResult.NUM_CHECKS      = NUM_CHECKS;
evResult.MODEL           = MODEL;
evResult.DELTA           = DELTA;
evResult.NUM_PERT_EDGES  = PERT_EDGES;
evResult.date            = dateStr;
evResult.seed            = seed0;
evResult.MEs             = MEs;
evResult.failedIdx       = failedIdx;
evResult.res             = all(resvec);
evResult.resvec          = resvec;
evResult.resVerifiedSet  = resVerifiedSet;
evResult.timeSet         = timeSet;
evResult.numNodes        = numNodes;
evResult.numEdges        = numEdges;

res = all(resvec);

% =========================================================================
% GNNV-STYLE OUTPUT FORMATTING
% =========================================================================

% After the main loop and before gathering results, add:

fprintf('\n========================================================\n');
fprintf('IEEE24 VERIFICATION SUMMARY (CORA)\n');
fprintf('========================================================\n\n');

fprintf('[Δ=%.4f]  ε = %.4f\n', DELTA, DELTA);

% true labels (0/1 in your table → +1 for 1-based)
y_true = data.target_label(:) + 1;

% predicted labels from CORA numeric forward
y_pred_cls = zeros(NUM_CHECKS,1);
for k = 1:NUM_CHECKS
    [nn_red, G, x_vec, ~, ~] = aux_constructGraph_ieee(data, k, nn);
    nn_red.resetGNN();
    options.nn = struct('graph', G);
    yk = nn_red.evaluate(x_vec, options);
    [~, y_pred_cls(k)] = max(yk);
end

acc_eps0 = mean(y_pred_cls(:) == y_true(1:NUM_CHECKS)) * 100;
fprintf('  Accuracy (ε=0)  : %.2f%%\n', acc_eps0);


% Certified total
num_certified = sum(resVerifiedSet(~isnan(resVerifiedSet)));
fprintf('  Certified total : %4d / %4d  (%.2f%%)\n', ...
    num_certified, NUM_CHECKS, mean(resVerifiedSet(~isnan(resVerifiedSet)))*100);

% Per-class breakdown
if DELTA == 0
    % Get actual predictions (convert from sanity check)
    % Assume resvec indicates correct predictions
    stable_indices = find(data.target_label == 0);
    unstable_indices = find(data.target_label == 1);
    
    % Certified per class
    certified_stable = sum(resVerifiedSet(stable_indices));
    total_stable = length(stable_indices);
    certified_unstable = sum(resVerifiedSet(unstable_indices));
    total_unstable = length(unstable_indices);
    
    fprintf('    ├─ stable     : %.2f%%  (%d / %d)\n', ...
        100*certified_stable/max(1,total_stable), certified_stable, total_stable);
    fprintf('    └─ unstable   : %.2f%%  (%d / %d)\n', ...
        100*certified_unstable/max(1,total_unstable), certified_unstable, total_unstable);
end

% Time statistics
fprintf('  Time            : %.1f s  (avg %.3f s/graph)\n', ...
    sum(timeSet(~isnan(timeSet))), mean(timeSet(~isnan(timeSet))));

fprintf('\n========================================================\n');

end

% =========================================================================
% HELPERS
% =========================================================================
function [nn, data, meta] = aux_load_ieee_flexible(modelFolder)
    % ----- MODEL -----
    model_json = fullfile(modelFolder, 'data', 'ieee24_cora_cascading_model_export.json');
    if ~exist(model_json, 'file')
        error('Model file not found: %s', model_json);
    end
    fprintf('Reading network from: %s\n', model_json);
    nn = neuralNetwork.readGNNetwork(model_json);

    % ----- DATA -----
    data_json = fullfile(modelFolder, 'data', 'ieee24_cora_cascading_data_export.json');
    if ~exist(data_json, 'file')
        error('Data file not found: %s', data_json);
    end
    fprintf('Reading data from: %s\n', data_json);

    [~, nm] = fileparts(data_json);
    low = lower(nm);
    if contains(low,'ieee39'),   tag='IEEE39';
    elseif contains(low,'ieee118'), tag='IEEE118';
    elseif contains(low,'ieee24'),  tag='IEEE24';
    else, tag='IEEE-UNKNOWN';
    end

    data = aux_convert_matrix_to_table(data_json);
    fprintf('Converted to %d graphs\n', height(data));
    meta = struct('dataset_tag', tag, 'data_json', data_json, 'model_json', model_json);
end

function data = aux_convert_matrix_to_table(data_json)
    jd  = jsondecode(fileread(data_json));
    headers = jd{1}; columns = jd{2};
    H = containers.Map(headers, 1:numel(headers));

    inputs        = columns{H('input')};
    outputs       = columns{H('output')};
    output_labels = columns{H('output_label')};
    target_labels = columns{H('target_label')};

    % Shapes
    if ndims(inputs) == 3
        N      = size(inputs, 1);
        Nnodes = size(inputs, 2);
        Nfeat  = size(inputs, 3);
    elseif ismatrix(inputs) && ~isvector(inputs)
        N   = size(inputs, 1);
        tot = size(inputs, 2);
        if mod(tot, 3) ~= 0
            error('Unexpected feature count: %d (cannot deduce nodes×features)', tot);
        end
        Nfeat  = 3;
        Nnodes = tot / 3;
    else
        error('Unexpected "input" format');
    end

    % Ensure outputs are N×CLS
    if isnumeric(outputs) && size(outputs,1) < size(outputs,2)
        outputs = outputs.';
    end

    % Build table (no edge_index column)
    data = table();
    for i = 1:N
        if ndims(inputs) == 3
            Xi = squeeze(inputs(i,:,:));      % [nodes x feat]
        else
            Xi = reshape(inputs(i,:), Nfeat, Nnodes).';
        end
        data.input{i}        = Xi;
        data.output{i}       = outputs(i,:)';
        data.output_label(i) = double(output_labels(i));
        data.target_label(i) = double(target_labels(i));
    end
end

function E0 = aux_create_default_edges(N)
    % IEEE24 FIXED edge list (34 unique undirected edges, 0-based)
    % This replaces the function in your gnn_eval_ieee script
    
    if N == 24
        E0 = [
            0,1; 0,2; 0,4; 1,3; 1,5; 2,8; 2,23; 3,8; 4,9; 5,9;
            6,7; 7,8; 7,9; 8,10; 8,11; 9,10; 9,11; 10,12; 10,13; 11,12;
            11,22; 12,22; 13,15; 14,15; 14,20; 14,20; 14,23; 15,16; 15,18; 16,17;
            16,21; 17,20; 17,20; 18,19; 18,19; 19,22; 19,22; 20,21
        ]'; 
    else
        % Simple line as fallback (undirected 0-based)
        E0 = zeros(2, N-1);
        for u = 0:N-2, v = u+1; E0(:,u+1) = [u; v]; end
    end
end

function G = aux_create_graph(numNodes, adj_0based)
    % --- GNNV-style adjacency (keep duplicate edge weights; add self-loops) ---
    E = adj_0based + 1;              % [2 x E], 1-based
    n = numNodes;

    if isempty(E), G = graph([], [], n); return; end

    src = E(1,:); 
    dst = E(2,:);

    % undirected + self-loops (exactly like your GNNV code)
    src_ud = [src, dst, 1:n];
    dst_ud = [dst, src, 1:n];
    w      = ones(1, numel(src_ud));

    % NOTE: DO NOT binarize with spones(A) here – keep duplicate weights
    A = sparse(src_ud, dst_ud, w, n, n);

    % keep weights inside the MATLAB graph
    G = graph(A);
end





function res = aux_isVerified(Y, target_label)
    W = eye(length(Y.c)); W(:,target_label) = W(:,target_label)-1;
    I = interval(W*Y);
    res = all(I.sup <= 0);
end

function [Gpert, idxPertEdges] = aux_perturb_graph_rmedge(G, numPertEdges)
    if numPertEdges<=0, idxPertEdges=[]; Gpert=G; return; end
    [~, r] = max(degree(G));
    T = G.minspantree('Root',r,'Type','forest');
    Gpert = G.rmedge(T.Edges.EndNodes(:,1), T.Edges.EndNodes(:,2));
    if Gpert.numedges==0, idxPertEdges=[]; return; end
    pick = randsample(Gpert.numedges, min(numPertEdges, Gpert.numedges));
    E = Gpert.Edges.EndNodes(pick,:);
    idxPertEdges = G.findedge(E(:,1),E(:,2));
end

function [nn_red, G, x_vec, y_ref, target_label] = aux_constructGraph_ieee(data, i, nn)
    Xorg = data.input{i};                    % [nodes x feat]
    y_ref = data.output{i};                  % [2 x 1]
    target_label = data.target_label(i) + 1; % 1-based class index

    % Always use the hardcoded IEEE-24 template (same as your GNNV intent)
    E0 = aux_create_default_edges(size(Xorg,1));   % 0-based 2×E
    G  = aux_create_graph(size(Xorg,1), E0);       % simple, undirected, no self-loops

    x_vec = Xorg(:);   % (feats x nodes)(:)
    nn_red = nn;
end


