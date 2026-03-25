function obj = readGNNetwork(file_path, varargin)
% readGNNetwork - reads and converts a gnn network into
% a cora neuralNetwork for verification
%
% Syntax:
%    obj = neuralNetwork.readGNNetwork(file_path,verbose)
%
% Inputs:
%    file_path - path to file (list of layer objects)
%    verbose - bool if information should be displayed
%
% Outputs:
%    obj - generated object
%
% Other m-files required: none
% Subfunctions: none
% MAT-files required: none
%
% See also: neuralNetwork/readONNXNetwork

% ------------------------------ BEGIN CODE -------------------------------

% parse input
if nargin < 1
    throw(CORAerror('CORA:notEnoughInputArgs', 1))
elseif nargin > 2
    throw(CORAerror('CORA:tooManyInputArgs', 2))
end
verbose = setDefaultValues({false}, varargin);
inputArgsCheck({ ...
    {file_path, 'att', {'char', 'string'}}; ...
    {verbose, 'att', 'logical'}; ...
})
if ~isfile(file_path)
    throw(CORAerror('CORA:fileNotFound', file_path));
end

% prepare and setup the model file containing weights and biases
fid = fopen(file_path);
raw = fread(fid, inf);
str = char(raw');
fclose(fid);
model = jsondecode(str);

% layers: cell array containing different types of layers

% calculating the number of layers
layer_number = length(model.layers);
layers = {};

% iterate through the fields of the file to check and append layers together
for i = 1:layer_number

    % read data (handle both struct array and cell array from jsondecode)
    if iscell(model.layers)
        layer_i = model.layers{i};
    else
        layer_i = model.layers(i);
    end
    type_i = layer_i.type;
    act_i = layer_i.act;

    % build layer(s) based on type
    switch(type_i)
        case "gcn"
            layers{end+1} = nnGCNLayer();
            layers{end+1} = nnGNNLinearLayer(layer_i.W, layer_i.b);

        case "lin"
            layers{end+1} = nnGNNLinearLayer(layer_i.W, layer_i.b);

        case 'global_add_pool'
            layers{end+1} = nnGNNGlobalPoolingLayer('add');

        case 'global_mean_pool'
            layers{end+1} = nnGNNGlobalPoolingLayer('mean');

        otherwise
            throw(CORAerror('CORA:wrongFieldValue', type_i, {'gcn', 'lin','global_add_pool','global_mean_pool'}))
    end

    % following by activation
    if ~isempty(act_i)
        layers{end+1} = nnActivationLayer.instantiateFromString(act_i);
    end
end

obj = neuralNetwork(layers);

% print the layers if verbose is true
if verbose
    display(obj)
end

end

% ------------------------------ END OF CODE ------------------------------
