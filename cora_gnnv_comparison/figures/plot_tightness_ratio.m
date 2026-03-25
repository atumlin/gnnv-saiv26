function plot_tightness_ratio(ratios_per_class, class_labels, dataset_name, varargin)
% PLOT_TIGHTNESS_RATIO - Bar chart of GNNV/CORA bound width ratio per class
%
% Inputs:
%   ratios_per_class : (n_classes x n_graphs) matrix of gnnv_width / cora_width
%   class_labels     : cell array of class names
%   dataset_name     : string for title
%
% Optional:
%   'colors' : struct with .cora, .gnnv fields
%   'save_path' : directory to save figure

p = inputParser;
addParameter(p, 'colors', struct(), @isstruct);
addParameter(p, 'save_path', '', @ischar);
parse(p, varargin{:});

opts = p.Results;

if isfield(opts.colors, 'gnnv')
    col = opts.colors.gnnv;
else
    col = [0.85, 0.33, 0.10];
end

n_classes = size(ratios_per_class, 1);
x = 1:n_classes;

% Compute mean and std across graphs
mean_ratio = mean(ratios_per_class, 2);
if size(ratios_per_class, 2) > 1
    std_ratio = std(ratios_per_class, 0, 2);
else
    std_ratio = zeros(n_classes, 1);
end

hold on;

% Reference line at ratio = 1
plot([0.4, n_classes + 0.6], [1, 1], '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.2);

% Bars
for ci = 1:n_classes
    bar_color = col;
    if mean_ratio(ci) > 1
        bar_color = [0.0, 0.45, 0.7];  % blue = CORA tighter on this class
    end
    fill([x(ci)-0.3, x(ci)+0.3, x(ci)+0.3, x(ci)-0.3], ...
        [0, 0, mean_ratio(ci), mean_ratio(ci)], ...
        bar_color, 'FaceAlpha', 0.7, 'EdgeColor', bar_color, 'LineWidth', 1);
    if std_ratio(ci) > 0
        plot([x(ci) x(ci)], [mean_ratio(ci)-std_ratio(ci), mean_ratio(ci)+std_ratio(ci)], ...
            '-k', 'LineWidth', 1.5);
        plot([x(ci)-0.1 x(ci)+0.1], [mean_ratio(ci)-std_ratio(ci), mean_ratio(ci)-std_ratio(ci)], ...
            '-k', 'LineWidth', 1);
        plot([x(ci)-0.1 x(ci)+0.1], [mean_ratio(ci)+std_ratio(ci), mean_ratio(ci)+std_ratio(ci)], ...
            '-k', 'LineWidth', 1);
    end
end

hold off;

% Formatting
xticks(x);
xticklabels(class_labels);
xlim([0.4, n_classes + 0.6]);
ylabel('GNNV Width / CORA Width', 'FontSize', 10);
xlabel('Output Class', 'FontSize', 10);
title(sprintf('%s: Bound Tightness Ratio', dataset_name), 'FontSize', 11, 'FontWeight', 'bold');
grid on; box on;
set(gca, 'GridLineStyle', '--', 'GridAlpha', 0.2, 'FontSize', 9);

% Annotation
text(n_classes + 0.3, 1.05, 'CORA tighter \uparrow', 'FontSize', 7, 'Color', [0.5 0.5 0.5], ...
    'HorizontalAlignment', 'right');
text(n_classes + 0.3, 0.95, 'GNNV tighter \downarrow', 'FontSize', 7, 'Color', [0.5 0.5 0.5], ...
    'HorizontalAlignment', 'right');

end
