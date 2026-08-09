function exportGlobalActionFrequencies(evaluationBatchFile, outputCsv)
%EXPORTGLOBALACTIONFREQUENCIES
% Extracts the global action-frequency table from evaluation_batch.mat.

arguments
    evaluationBatchFile (1,1) string
    outputCsv (1,1) string = ""
end

if ~isfile(evaluationBatchFile)
    error("File not found: %s", evaluationBatchFile);
end

S = load(evaluationBatchFile, "allActions");

if ~isfield(S, "allActions")
    error("The MAT file does not contain the variable allActions.");
end

validCells = ~cellfun(@isempty, S.allActions);

if ~any(validCells)
    error("allActions does not contain valid episodes.");
end

allExecutedActions = vertcat(S.allActions{validCells});

validRows = all(isfinite(allExecutedActions), 2);
allExecutedActions = allExecutedActions(validRows,:);

[uniqueActions, ~, actionId] = unique(allExecutedActions, "rows", "sorted");

counts = accumarray(actionId, 1);
percentages = 100 * counts / sum(counts);

variableNames = { ...
    'Motor1', 'Motor2', 'Motor3', 'Motor4', ...
    'Count', 'Percentage'};

actionTable = array2table( ...
    [uniqueActions, counts, percentages], ...
    'VariableNames', variableNames);

actionTable = sortrows(actionTable, 'Percentage', 'descend');

if strlength(outputCsv) == 0
    outputCsv = fullfile(fileparts(evaluationBatchFile), ...
        "global_action_frequencies.csv");
end

writetable(actionTable, outputCsv);

fprintf("\nActions used: %d of 81 (%.2f%% global coverage)\n", ...
    height(actionTable), 100 * height(actionTable) / 81);

fprintf("Top-1 share: %.2f%%\n", ...
    sum(actionTable.Percentage(1:min(1,height(actionTable)))));

fprintf("Top-2 share: %.2f%%\n", ...
    sum(actionTable.Percentage(1:min(2,height(actionTable)))));

fprintf("Top-5 share: %.2f%%\n", ...
    sum(actionTable.Percentage(1:min(5,height(actionTable)))));

disp(actionTable);
fprintf("Saved: %s\n", outputCsv);
end
