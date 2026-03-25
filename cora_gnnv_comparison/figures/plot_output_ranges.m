function plot_output_ranges(cora_lb, cora_ub, gnnv_lb, gnnv_ub, y_nom, pred_cls, varargin)
% PLOT_OUTPUT_RANGES - Overlaid CORA vs GNNV output range bars for one graph
%
% Plots vertical bars per output class showing [lb, ub] for both methods
% on the same axes with slight x-offset for direct tightness comparison.
%
% Inputs:
%   cora_lb, cora_ub : (C x 1) CORA output bounds
%   gnnv_lb, gnnv_ub : (C x 1) GNNV output bounds
%   y_nom            : (C x 1) nominal output vector
%   pred_cls         : predicted class index (1-indexed)
%
% Optional parameters:
%   'class_labels'      : cell array of class names (default: 'C1','C2',...)
%   'title_str'         : subplot title
%   'show_legend'       : true/false (default: false)
%   'robustness_label'  : e.g. 'Both Verified', 'GNNV Only', etc.
%   'samples'           : (C x n_samples) MC sample outputs
%   'colors'            : struct with .cora, .gnnv fields (RGB triplets)

p = inputParser;
addParameter(p, 'class_labels', {}, @iscell);
addParameter(p, 'title_str', '', @ischar);
addParameter(p, 'show_legend', false, @islogical);
addParameter(p, 'robustness_label', '', @ischar);
addParameter(p, 'samples', [], @isnumeric);
addParameter(p, 'colors', struct(), @isstruct);
parse(p, varargin{:});

opts = p.Results;
n_classes = length(cora_lb);

% Default colors
if isfield(opts.colors, 'cora')
    col_cora = opts.colors.cora;
else
    col_cora = [0.0, 0.45, 0.7];
end
if isfield(opts.colors, 'gnnv')
    col_gnnv = opts.colors.gnnv;
else
    col_gnnv = [0.85, 0.33, 0.10];
end
col_sample = [0.5, 0.5, 0.5];
col_nominal = [0.0, 0.0, 0.0];

% Default class labels
if isempty(opts.class_labels)
    if n_classes == 2
        class_labels = {'C1', 'C2'};
    else
        class_labels = arrayfun(@(c) sprintf('C%d', c), 1:n_classes, 'UniformOutput', false);
    end
else
    class_labels = opts.class_labels;
end

x = 1:n_classes;
bar_w = 0.15;  % x-offset for each method
cap_w = 0.08;  % half-width of cap markers

hold on;

% Highlight predicted class with subtle background
x_pred = x(pred_cls);
fill([x_pred-0.4, x_pred+0.4, x_pred+0.4, x_pred-0.4], ...
    [min([cora_lb; gnnv_lb])-0.5, min([cora_lb; gnnv_lb])-0.5, ...
     max([cora_ub; gnnv_ub])+0.5, max([cora_ub; gnnv_ub])+0.5], ...
    [0.18, 0.80, 0.44], 'FaceAlpha', 0.08, 'EdgeColor', 'none');

% MC samples (plot first so bars draw over them)
if ~isempty(opts.samples)
    n_samples = size(opts.samples, 2);
    for ci = 1:n_classes
        jitter = (rand(1, n_samples) - 0.5) * 0.5;
        plot(x(ci) + jitter, opts.samples(ci, :), '.', ...
            'Color', [col_sample, 0.3], 'MarkerSize', 3);
    end
end

% CORA bars (left offset)
for ci = 1:n_classes
    xc = x(ci) - bar_w;
    plot([xc xc], [cora_lb(ci) cora_ub(ci)], '-', ...
        'Color', col_cora, 'LineWidth', 2.5);
    plot([xc-cap_w xc+cap_w], [cora_lb(ci) cora_lb(ci)], '-', ...
        'Color', col_cora, 'LineWidth', 2);
    plot([xc-cap_w xc+cap_w], [cora_ub(ci) cora_ub(ci)], '-', ...
        'Color', col_cora, 'LineWidth', 2);
end

% GNNV bars (right offset)
for ci = 1:n_classes
    xg = x(ci) + bar_w;
    plot([xg xg], [gnnv_lb(ci) gnnv_ub(ci)], '-', ...
        'Color', col_gnnv, 'LineWidth', 2.5);
    plot([xg-cap_w xg+cap_w], [gnnv_lb(ci) gnnv_lb(ci)], '-', ...
        'Color', col_gnnv, 'LineWidth', 2);
    plot([xg-cap_w xg+cap_w], [gnnv_ub(ci) gnnv_ub(ci)], '-', ...
        'Color', col_gnnv, 'LineWidth', 2);
end

% Nominal output
plot(x, y_nom(:)', 'x', 'Color', col_nominal, 'MarkerSize', 8, 'LineWidth', 2);

hold off;

% Formatting
xticks(x);
xticklabels(class_labels);
xlim([0.4, n_classes + 0.6]);
xlabel('Output Class', 'FontSize', 14);
ylabel('Logit Value', 'FontSize', 14);
grid on; box on;
set(gca, 'GridLineStyle', '--', 'GridAlpha', 0.2, 'FontSize', 12);

% Title with robustness annotation
if ~isempty(opts.robustness_label) && ~isempty(opts.title_str)
    title({opts.title_str, sprintf('(%s)', opts.robustness_label)}, ...
        'FontSize', 16, 'FontWeight', 'bold');
elseif ~isempty(opts.title_str)
    title(opts.title_str, 'FontSize', 16, 'FontWeight', 'bold');
end

% Legend
if opts.show_legend
    hold on;
    h1 = plot(nan, nan, '-', 'Color', col_cora, 'LineWidth', 2.5);
    h2 = plot(nan, nan, '-', 'Color', col_gnnv, 'LineWidth', 2.5);
    h3 = plot(nan, nan, 'kx', 'MarkerSize', 8, 'LineWidth', 2);
    handles = [h1, h2, h3];
    labels = {'CORA (polyZonotope)', 'GNNV (GraphStar)', 'Nominal'};
    if ~isempty(opts.samples)
        h4 = plot(nan, nan, '.', 'Color', col_sample, 'MarkerSize', 10);
        handles(end+1) = h4;
        labels{end+1} = 'MC samples';
    end
    hold off;
    legend(handles, labels, 'Location', 'best', 'FontSize', 12);
end

end
