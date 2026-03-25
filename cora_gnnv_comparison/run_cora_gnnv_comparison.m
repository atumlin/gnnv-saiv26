function run_cora_gnnv_comparison(varargin)
% RUN_CORA_GNNV_COMPARISON - CORA vs GNNV with relax-star ablation
%
% Runs CORA, GNNV approx-star, and GNNV relax-star (multiple factors)
% on ENZYMES, PROTEINS, IEEE24 CFA with best-seed models.
%
% Usage:
%   run_cora_gnnv_comparison()
%   run_cora_gnnv_comparison('dataset', 'ENZYMES')
%   run_cora_gnnv_comparison('model_base_dir', 'training/models')
%   run_cora_gnnv_comparison('relax_factors', [0.9 0.8 0.5])

%% Parse arguments
p = inputParser;
addParameter(p, 'dataset', 'all', @ischar);
addParameter(p, 'eps_list', [0.005, 0.01, 0.02], @isnumeric);
addParameter(p, 'relax_factors', [0.9, 0.8, 0.5], @isnumeric);
addParameter(p, 'model_base_dir', '', @ischar);  % empty = use defaults
addParameter(p, 'num_ieee24_graphs', 100, @isnumeric);
parse(p, varargin{:});

eps_list = p.Results.eps_list;
relax_factors = p.Results.relax_factors;
n_eps = length(eps_list);

%% Enforce serial execution for fair timing
pool = gcp('nocreate');
if ~isempty(pool)
    fprintf('Shutting down parallel pool (%d workers) for serial timing.\n', pool.NumWorkers);
    delete(pool);
end
fprintf('Execution mode: serial (single-threaded)\n\n');

%% Setup paths
comp_root = fileparts(mfilename('fullpath'));
gnnv2_root = fileparts(comp_root);

CORA_ROOT = fullfile(gnnv2_root, 'cora_gnn_verification', 'cora');
NNV_ROOT  = fullfile(gnnv2_root, 'nnv');
addpath(genpath(CORA_ROOT), '-begin');
addpath(genpath(NNV_ROOT), '-begin');
addpath(fullfile(comp_root, 'cora'), '-begin');
addpath(fullfile(comp_root, 'gnnv'), '-begin');

%% Model directories
if isempty(p.Results.model_base_dir)
    % Default: use original model locations
    default_models = fullfile(gnnv2_root, 'cora_gnn_verification', 'experiments', 'models');
    model_dirs = struct( ...
        'ENZYMES', fullfile(default_models, 'ENZYMES_relu_42'), ...
        'PROTEINS', fullfile(default_models, 'PROTEINS_relu_42'), ...
        'IEEE24_CFA', comp_root);
else
    base = p.Results.model_base_dir;
    if ~isfolder(base)
        base = fullfile(comp_root, base);
    end
    % Find best seed per dataset from eval_results.json
    model_dirs = find_best_seeds(base);
end

%% Dataset definitions
datasets = {};
if strcmp(p.Results.dataset, 'all') || strcmpi(p.Results.dataset, 'ENZYMES')
    datasets{end+1} = struct('name', 'ENZYMES', 'type', 'standard', ...
        'model_dir', model_dirs.ENZYMES);
end
if strcmp(p.Results.dataset, 'all') || strcmpi(p.Results.dataset, 'PROTEINS')
    datasets{end+1} = struct('name', 'PROTEINS', 'type', 'standard', ...
        'model_dir', model_dirs.PROTEINS);
end
if strcmp(p.Results.dataset, 'all') || strcmpi(p.Results.dataset, 'IEEE24_CFA')
    datasets{end+1} = struct('name', 'IEEE24_CFA', 'type', 'ieee24', ...
        'model_dir', model_dirs.IEEE24_CFA, 'num_graphs', p.Results.num_ieee24_graphs);
end

if isempty(datasets)
    error('No datasets selected. Options: ENZYMES, PROTEINS, IEEE24_CFA, all');
end

%% Create timestamped results directory
ts = datestr(datetime, 'yymmdd-HHMMSS');
out_dir = fullfile(comp_root, 'results', ts);
mkdir(out_dir);

%% Print header
fprintf('\n================================================================\n');
fprintf('  CORA vs GNNV Comparison (ReLU models)\n');
fprintf('================================================================\n');
fprintf('Datasets: %s\n', strjoin(cellfun(@(d) d.name, datasets, 'uni', 0), ', '));
fprintf('Epsilon values: %s\n', mat2str(eps_list));
fprintf('Relax factors: %s\n', mat2str(relax_factors));
fprintf('Methods: CORA, approx-star');
for rf = relax_factors
    fprintf(', relax-star(%.1f)', rf);
end
fprintf('\nResults: %s\n', out_dir);
fprintf('================================================================\n\n');

total_start = tic;
all_results = struct();

%% Main loop
for d = 1:length(datasets)
    ds = datasets{d};
    fprintf('\n================================================================\n');
    fprintf('  Dataset: %s\n', ds.name);
    fprintf('  Model: %s\n', ds.model_dir);
    fprintf('================================================================\n\n');

    ds_dir = fullfile(out_dir, ds.name);
    mkdir(ds_dir);

    ds_results = struct();

    % ── CORA ─────────────────────────────────────────────────────────
    fprintf('--- CORA ---\n');
    if strcmp(ds.type, 'standard')
        ds_results.cora = run_cora_standard(ds.model_dir, eps_list);
    else
        ds_results.cora = run_cora_ieee24(comp_root, eps_list, ds.num_graphs);
    end

    % Partial save after CORA
    save(fullfile(ds_dir, 'results_partial.mat'), 'ds_results', 'eps_list', 'relax_factors');

    % ── GNNV approx-star ─────────────────────────────────────────────
    fprintf('\n--- GNNV (approx-star) ---\n');
    if strcmp(ds.type, 'standard')
        ds_results.gnnv = run_gnnv_standard(ds.model_dir, eps_list, 0);
    else
        ds_results.gnnv = run_gnnv_ieee24(comp_root, eps_list, ds.num_graphs, 0);
    end

    % Partial save after approx-star
    save(fullfile(ds_dir, 'results_partial.mat'), 'ds_results', 'eps_list', 'relax_factors');

    % ── GNNV relax-star (multiple factors) ────────────────────────────
    for ri = 1:length(relax_factors)
        rf = relax_factors(ri);
        rf_key = sprintf('gnnv_relax_%s', strrep(sprintf('%.1f', rf), '.', ''));
        fprintf('\n--- GNNV (relax-star, factor=%.1f) ---\n', rf);

        if strcmp(ds.type, 'standard')
            ds_results.(rf_key) = run_gnnv_standard(ds.model_dir, eps_list, rf);
        else
            ds_results.(rf_key) = run_gnnv_ieee24(comp_root, eps_list, ds.num_graphs, rf);
        end

        % Partial save after each relax factor
        save(fullfile(ds_dir, 'results_partial.mat'), 'ds_results', 'eps_list', 'relax_factors');
    end

    % Write summary CSV
    write_summary_csv(ds_results, eps_list, relax_factors, ds_dir, ds.name);

    % Save final dataset results
    save(fullfile(ds_dir, 'results.mat'), 'ds_results', 'eps_list', 'relax_factors');
    all_results.(ds.name) = ds_results;
end

%% Save combined results
total_time = toc(total_start);
save(fullfile(out_dir, 'all_results.mat'), 'all_results', 'eps_list', 'relax_factors', 'total_time');

%% Grand summary
print_grand_summary(all_results, eps_list, relax_factors);

fprintf('\nTotal time: %.1f seconds (%.1f minutes)\n', total_time, total_time/60);
fprintf('Results saved to: %s\n', out_dir);
end


%% =========================================================================
%  CORA — standard datasets
%  =========================================================================

function res = run_cora_standard(model_dir, eps_list)
    n_eps = length(eps_list);
    certified = zeros(n_eps, 1);
    total = zeros(n_eps, 1);
    time_s = zeros(n_eps, 1);

    for ei = 1:n_eps
        eps = eps_list(ei);
        fprintf('[eps=%.4f] ', eps);
        t0 = tic;
        [~, ev] = cora_graph_classification_eval([], model_dir, eps);
        time_s(ei) = toc(t0);
        certified(ei) = sum(ev.resVerifiedSet);
        total(ei) = ev.NUM_CHECKS;
        fprintf('Certified: %d/%d (%.1f%%) in %.1fs\n', ...
            certified(ei), total(ei), 100*certified(ei)/total(ei), time_s(ei));
    end

    res = struct('verified', certified, 'total', total, 'time', time_s);
end


%% =========================================================================
%  CORA — IEEE24
%  =========================================================================

function res = run_cora_ieee24(comp_root, eps_list, num_graphs)
    n_eps = length(eps_list);
    certified = zeros(n_eps, 1);
    total = zeros(n_eps, 1);
    time_s = zeros(n_eps, 1);

    idx_file = fullfile(comp_root, 'data', 'common_graph_indices.mat');
    load(idx_file, 'common_correct_indices');
    graph_indices = common_correct_indices(1:num_graphs);

    for ei = 1:n_eps
        eps = eps_list(ei);
        fprintf('[eps=%.4f] ', eps);
        t0 = tic;
        [~, ev] = cora_ieee_eval(num_graphs, comp_root, eps, 0, false, false, graph_indices);
        time_s(ei) = toc(t0);
        certified(ei) = sum(ev.resVerifiedSet);
        total(ei) = ev.NUM_CHECKS;
        fprintf('Certified: %d/%d (%.1f%%) in %.1fs\n', ...
            certified(ei), total(ei), 100*certified(ei)/total(ei), time_s(ei));
    end

    res = struct('verified', certified, 'total', total, 'time', time_s);
end


%% =========================================================================
%  GNNV — standard datasets
%  =========================================================================

function res = run_gnnv_standard(model_dir, eps_list, relax_factor)
    if relax_factor > 0
        gnnv_out = reach_graph_classification_gnnv(model_dir, eps_list, ...
            'relax_factor', relax_factor);
    else
        gnnv_out = reach_graph_classification_gnnv(model_dir, eps_list);
    end

    n_eps = length(eps_list);
    verified = zeros(n_eps, 1);
    total = zeros(n_eps, 1);
    time_s = zeros(n_eps, 1);
    for ei = 1:n_eps
        verified(ei) = gnnv_out.num_verified(ei);
        total(ei) = gnnv_out.num_tested(ei);
        time_s(ei) = gnnv_out.total_time(ei);
    end

    res = struct('verified', verified, 'total', total, 'time', time_s);
end


%% =========================================================================
%  GNNV — IEEE24
%  =========================================================================

function res = run_gnnv_ieee24(comp_root, eps_list, num_graphs, relax_factor)
    n_eps = length(eps_list);
    verified = zeros(n_eps, 1);
    total = zeros(n_eps, 1);
    time_s = zeros(n_eps, 1);

    idx_file = fullfile(comp_root, 'data', 'common_graph_indices.mat');
    load(idx_file, 'common_correct_indices');
    graph_indices = common_correct_indices(1:num_graphs);

    for ei = 1:n_eps
        eps = eps_list(ei);
        fprintf('[eps=%.4f] ', eps);
        t0 = tic;
        if relax_factor > 0
            [isRobust, ~, tested_idx] = reach_ieee24_gnnv_single_epsilon( ...
                comp_root, eps, graph_indices, '', relax_factor);
        else
            [isRobust, ~, tested_idx] = reach_ieee24_gnnv_single_epsilon( ...
                comp_root, eps, graph_indices);
        end
        time_s(ei) = toc(t0);
        verified(ei) = sum(isRobust);
        total(ei) = length(tested_idx);
        fprintf('  Verified: %d/%d (%.1f%%) in %.1fs\n', ...
            verified(ei), total(ei), 100*verified(ei)/total(ei), time_s(ei));
    end

    res = struct('verified', verified, 'total', total, 'time', time_s);
end


%% =========================================================================
%  FIND BEST SEEDS
%  =========================================================================

function model_dirs = find_best_seeds(base_dir)
    datasets = {'ENZYMES', 'PROTEINS', 'IEEE24_CFA'};
    seeds = 1:5;
    model_dirs = struct();

    for d = 1:length(datasets)
        ds = datasets{d};
        best_acc = -1;
        best_dir = '';

        for s = seeds
            seed_dir = fullfile(base_dir, sprintf('%s_relu_%d', ds, s));
            eval_file = fullfile(seed_dir, 'eval_results.json');
            if ~isfile(eval_file), continue; end

            txt = fileread(eval_file);
            data = jsondecode(txt);
            acc = data.test_accuracy;
            if acc > best_acc
                best_acc = acc;
                best_dir = seed_dir;
            end
        end

        if isempty(best_dir)
            warning('No models found for %s in %s', ds, base_dir);
            model_dirs.(ds) = '';
        else
            fprintf('Best %s: %s (acc=%.4f)\n', ds, best_dir, best_acc);
            model_dirs.(ds) = best_dir;
        end
    end
end


%% =========================================================================
%  WRITE SUMMARY CSV
%  =========================================================================

function write_summary_csv(ds_results, eps_list, relax_factors, out_dir, name)
    csv_file = fullfile(out_dir, 'summary.csv');
    fid = fopen(csv_file, 'w');

    % Header
    header = 'Method,Epsilon,Verified,Total,Pct_Verified,Time_s,Time_Per_Graph';
    fprintf(fid, '%s\n', header);

    methods = {'cora', 'gnnv'};
    method_labels = {'CORA', 'GNNV_approx_star'};
    for rf = relax_factors
        rf_key = sprintf('gnnv_relax_%s', strrep(sprintf('%.1f', rf), '.', ''));
        methods{end+1} = rf_key; %#ok<AGROW>
        method_labels{end+1} = sprintf('GNNV_relax_%.1f', rf); %#ok<AGROW>
    end

    for mi = 1:length(methods)
        m = methods{mi};
        if ~isfield(ds_results, m), continue; end
        r = ds_results.(m);

        for ei = 1:length(eps_list)
            v = r.verified(ei);
            t = r.total(ei);
            pct = 100 * v / max(t, 1);
            pg = r.time(ei) / max(t, 1);

            fprintf(fid, '%s,%.4f,%d,%d,%.2f,%.2f,%.4f\n', ...
                method_labels{mi}, eps_list(ei), v, t, pct, r.time(ei), pg);
        end
    end

    fclose(fid);
    fprintf('Saved: %s\n', csv_file);
end


%% =========================================================================
%  GRAND SUMMARY
%  =========================================================================

function print_grand_summary(all_results, eps_list, relax_factors)
    fprintf('\n================================================================\n');
    fprintf('  GRAND SUMMARY\n');
    fprintf('================================================================\n\n');

    ds_names = fieldnames(all_results);
    for d = 1:length(ds_names)
        ds_name = ds_names{d};
        r = all_results.(ds_name);

        fprintf('--- %s ---\n', ds_name);

        % Header
        fprintf('%-8s | %15s | %15s', 'Epsilon', 'CORA', 'Approx-star');
        for rf = relax_factors
            fprintf(' | %15s', sprintf('Relax(%.1f)', rf));
        end
        fprintf('\n');
        fprintf('%s\n', repmat('-', 1, 35 + 18*length(relax_factors)));

        for ei = 1:length(eps_list)
            cr = r.cora;
            gr = r.gnnv;

            fprintf('%-8.4f | %4d/%4d %5.2fs', eps_list(ei), ...
                cr.verified(ei), cr.total(ei), cr.time(ei)/max(cr.total(ei),1));
            fprintf(' | %4d/%4d %5.2fs', ...
                gr.verified(ei), gr.total(ei), gr.time(ei)/max(gr.total(ei),1));

            for rf = relax_factors
                rf_key = sprintf('gnnv_relax_%s', strrep(sprintf('%.1f', rf), '.', ''));
                if isfield(r, rf_key)
                    rr = r.(rf_key);
                    fprintf(' | %4d/%4d %5.2fs', ...
                        rr.verified(ei), rr.total(ei), rr.time(ei)/max(rr.total(ei),1));
                else
                    fprintf(' | %15s', 'N/A');
                end
            end
            fprintf('\n');
        end
        fprintf('\n');
    end
end
