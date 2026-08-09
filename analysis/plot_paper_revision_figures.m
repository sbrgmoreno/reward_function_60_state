function plot_paper_revision_figures()
%PLOT_PAPER_REVISION_FIGURES
% Generates the revised manuscript figures from the batch-evaluation files.
%
% REQUIRED in each experiment folder:
%   evaluation_per_episode.csv
%
% OPTIONAL, for Figures 7 and 8:
%   global_action_frequencies.csv
%
% The action-frequency CSV must contain:
%   Motor1, Motor2, Motor3, Motor4, Count, Percentage
%
% Figures generated:
%   Fig5_classical_metrics_boxplots.png/.pdf
%   Fig6_behavioral_metrics_boxplots.png/.pdf
%   Fig7_global_action_distribution.png/.pdf
%   Fig8_policy_concentration.png/.pdf
%
% Also generated:
%   combined_evaluation_summary.csv
%   policy_concentration_summary.csv
%
% MATLAB R2020b or newer is recommended because this script uses tiledlayout
% and boxchart.

clear; clc; close all;

%% =======================================================================
% USER PATHS: CHANGE ONLY THESE FOLDERS
% ========================================================================

cfg.C1.folder = "C:\trainedAgentsProtesisNew\00_oldy\_\26-07-02 18 25 40_State_60_1000_reward_265\BatchEvaluation_R2.6.3_State52_Tracking_20260801_014128";%"C:\CHANGE_THIS\C1_State60_Tracking";
cfg.C2.folder = "C:\trainedAgentsProtesisNew\00_oldy\_\26-07-03 23 51 13_state_52_1000_reward_263\BatchEvaluation_R2.6.3_State52_Tracking_20260730_183051";%"C:\CHANGE_THIS\C2_State52_Tracking";
cfg.C3.folder = "C:\trainedAgentsProtesisNew\00_oldy\_\26-07-04 21 58 34_state_52_1000_reward_270\BatchEvaluation_R2.6.3_State52_Tracking_20260731_225759";%"C:\CHANGE_THIS\C3_State52_TargetFree";

cfg.C1.label = "State60 + Tracking";
cfg.C2.label = "State52 + Tracking";
cfg.C3.label = "State52 + Target-Free";

cfg.outputDir = fullfile(pwd, "Paper_Revision_Figures_Improved");
cfg.actionFrequencyFile = "global_action_frequencies.csv";

cfg.dpi = 300;
cfg.fontName = "Arial";
cfg.fontSize = 10;
cfg.figureWidthCm = 18;
cfg.figureHeightCm = 13;

cfg.colors = [
    0.0000 0.2500 0.9500
    0.9000 0.0500 0.0500
    0.0000 0.5500 0.1200
];

if ~exist(cfg.outputDir, "dir")
    mkdir(cfg.outputDir);
end

%% Load experiments
expC1 = loadExperiment(cfg.C1.folder, cfg.C1.label, cfg.actionFrequencyFile);
expC2 = loadExperiment(cfg.C2.folder, cfg.C2.label, cfg.actionFrequencyFile);
expC3 = loadExperiment(cfg.C3.folder, cfg.C3.label, cfg.actionFrequencyFile);
experiments = [expC1, expC2, expC3];

fprintf("\n===== LOADED EVALUATIONS =====\n");
for i = 1:numel(experiments)
    fprintf("%s: %d successful episodes\n", ...
        experiments(i).label, height(experiments(i).episodes));
end

%% =======================================================================
% FIGURE 5: CLASSICAL METRICS
% ========================================================================

fig5 = figure("Color","w","Units","centimeters", ...
    "Position",[2 2 cfg.figureWidthCm cfg.figureHeightCm]);

tl5 = tiledlayout(fig5,2,2,"TileSpacing","compact","Padding","compact");

% (a) Success Rate: mean + 95% CI
ax = nexttile(tl5);
plotMeanCI(ax, experiments, "SuccessRatePercent", ...
    "Success rate (%)", cfg);
title(ax,"(a)","FontWeight","normal");

% (b) Final Error Norm
ax = nexttile(tl5);
plotCleanBoxchart(ax, experiments, "FinalErrorNorm", ...
    "Final error norm", cfg);
title(ax,"(b)","FontWeight","normal");

% (c) Final Mean Absolute Error
ax = nexttile(tl5);
plotCleanBoxchart(ax, experiments, "FinalMeanAbsoluteError", ...
    "Final mean absolute error", cfg);
title(ax,"(c)","FontWeight","normal");

% (d) MSE
ax = nexttile(tl5);
plotCleanBoxchart(ax, experiments, "MSE", ...
    "Mean squared error", cfg);
title(ax,"(d)","FontWeight","normal");

sgtitle(tl5, ...
    "Classical performance metrics over 300 evaluation episodes", ...
    "FontName",cfg.fontName,"FontWeight","bold");

annotation(fig5,"textbox",[0.35 0.005 0.3 0.03], ...
    "String","n = 300 episodes per configuration", ...
    "HorizontalAlignment","center", ...
    "EdgeColor","none", ...
    "FontName",cfg.fontName, ...
    "FontSize",cfg.fontSize-1);

exportFigure(fig5,cfg.outputDir,"Fig5_classical_metrics_improved",cfg.dpi);

%% =======================================================================
% FIGURE 6: BEHAVIORAL METRICS
% ========================================================================

fig6 = figure("Color","w","Units","centimeters", ...
    "Position",[2 2 cfg.figureWidthCm cfg.figureHeightCm]);

tl6 = tiledlayout(fig6,2,2,"TileSpacing","compact","Padding","compact");

% (a) Null Action Ratio: mean + 95% CI
ax = nexttile(tl6);
plotMeanCI(ax, experiments, "NullActionRatio", ...
    "Null action ratio", cfg);
title(ax,"(a)","FontWeight","normal");

% (b) EASU
ax = nexttile(tl6);
plotCleanBoxchart(ax, experiments, "EASU", ...
    "Effective action-space usage", cfg);
title(ax,"(b)","FontWeight","normal");

% (c) Action entropy
ax = nexttile(tl6);
plotCleanBoxchart(ax, experiments, "ActionEntropyBits", ...
    "Action entropy (bits)", cfg);
title(ax,"(c)","FontWeight","normal");

% (d) Average Joint Velocity
ax = nexttile(tl6);
plotCleanBoxchart(ax, experiments, "AverageJointVelocity", ...
    "Average joint velocity", cfg);
title(ax,"(d)","FontWeight","normal");

sgtitle(tl6, ...
    "Behavioral policy metrics over 300 evaluation episodes", ...
    "FontName",cfg.fontName,"FontWeight","bold");

annotation(fig6,"textbox",[0.35 0.005 0.3 0.03], ...
    "String","n = 300 episodes per configuration", ...
    "HorizontalAlignment","center", ...
    "EdgeColor","none", ...
    "FontName",cfg.fontName, ...
    "FontSize",cfg.fontSize-1);

exportFigure(fig6,cfg.outputDir,"Fig6_behavioral_metrics_improved",cfg.dpi);

%% =======================================================================
% FIGURE 7: ACTION-SPACE COVERAGE
% ========================================================================

coverage = zeros(1,numel(experiments));
uniqueActions = zeros(1,numel(experiments));

for i = 1:numel(experiments)
    uniqueActions(i) = height(experiments(i).actions);
    coverage(i) = 100 * uniqueActions(i) / 81;
end

fig7 = figure("Color","w","Units","centimeters", ...
    "Position",[2 2 cfg.figureWidthCm 9]);

ax7 = axes(fig7);
b = bar(ax7,1:3,coverage,0.62,"FaceColor","flat","EdgeColor","none");

for i = 1:3
    b.CData(i,:) = cfg.colors(i,:);
end

xticks(ax7,1:3);
xticklabels(ax7,string({experiments.label}));
xtickangle(ax7,15);
ylabel(ax7,"Global action-space coverage (%)");
ylim(ax7,[0 max(50,ceil(max(coverage)/10)*10+5)]);
grid(ax7,"on");
ax7.GridAlpha = 0.15;
ax7.FontName = cfg.fontName;
ax7.FontSize = cfg.fontSize;

for i = 1:3
    text(ax7,i,coverage(i)+1.2, ...
        sprintf("%.1f%%\n(%d/81)",coverage(i),uniqueActions(i)), ...
        "HorizontalAlignment","center", ...
        "FontName",cfg.fontName, ...
        "FontSize",cfg.fontSize);
end

title(ax7,"Global action-space coverage over 300 evaluation episodes", ...
    "FontName",cfg.fontName,"FontWeight","bold");

exportFigure(fig7,cfg.outputDir,"Fig7_action_space_coverage",cfg.dpi);

%% =======================================================================
% FIGURE 8: POLICY CONCENTRATION
% ========================================================================

concentration = buildPolicyConcentration(experiments);

fig8 = figure("Color","w","Units","centimeters", ...
    "Position",[2 2 cfg.figureWidthCm 10]);

ax8 = axes(fig8);

% Rows: Top1, Top2, Top5
% Columns: C1, C2, C3
values = [
    concentration.Top1Share'
    concentration.Top2Share'
    concentration.Top5Share'
];

b = bar(ax8,values,"grouped");

for i = 1:numel(b)
    b(i).FaceColor = cfg.colors(i,:);
    b(i).EdgeColor = "none";
end

xticks(ax8,1:3);
xticklabels(ax8,["Top-1 action","Top-2 actions","Top-5 actions"]);
ylabel(ax8,"Cumulative command frequency (%)");
ylim(ax8,[0 105]);
grid(ax8,"on");
ax8.GridAlpha = 0.15;
ax8.FontName = cfg.fontName;
ax8.FontSize = cfg.fontSize;

legend(ax8,string({experiments.label}), ...
    "Location","northwest","Box","off");

title(ax8,"Policy concentration across experimental configurations", ...
    "FontName",cfg.fontName,"FontWeight","bold");

for k = 1:numel(b)
    x = b(k).XEndPoints;
    y = b(k).YEndPoints;
    labels = compose("%.1f",y);
    text(ax8,x,y+1.2,labels, ...
        "HorizontalAlignment","center", ...
        "FontSize",8, ...
        "FontName",cfg.fontName);
end

exportFigure(fig8,cfg.outputDir,"Fig8_policy_concentration_improved",cfg.dpi);

writetable(concentration, ...
    fullfile(cfg.outputDir,"policy_concentration_summary.csv"));

%% =======================================================================
% FIGURE 9: TOP-15 GLOBAL ACTION DISTRIBUTIONS
% ========================================================================

fig9 = figure("Color","w","Units","centimeters", ...
    "Position",[2 2 cfg.figureWidthCm 18]);

tl9 = tiledlayout(fig9,3,1,"TileSpacing","compact","Padding","compact");

for i = 1:3
    ax = nexttile(tl9);

    A = sortrows(experiments(i).actions,"Percentage","descend");
    topN = min(15,height(A));
    A = A(1:topN,:);

    labels = strings(topN,1);
    for k = 1:topN
        labels(k) = actionToString(A{k,1:4});
    end

    % Horizontal bars improve readability of action vectors.
    barh(ax,1:topN,A.Percentage, ...
        "FaceColor",cfg.colors(i,:), ...
        "EdgeColor","none");

    yticks(ax,1:topN);
    yticklabels(ax,labels);
    set(ax,"YDir","reverse");

    xlabel(ax,"Execution frequency (%)");
    title(ax,sprintf("(%s) %s",char('a'+i-1),experiments(i).label), ...
        "FontWeight","normal","FontName",cfg.fontName);

    xlim(ax,[0 max(A.Percentage)*1.18]);
    grid(ax,"on");
    ax.GridAlpha = 0.15;
    ax.FontName = cfg.fontName;
    ax.FontSize = cfg.fontSize-1;

    for k = 1:topN
        text(ax,A.Percentage(k)+0.3,k,sprintf("%.1f",A.Percentage(k)), ...
            "VerticalAlignment","middle", ...
            "FontSize",8, ...
            "FontName",cfg.fontName);
    end
end

sgtitle(tl9, ...
    "Fifteen most frequent actions over 300 evaluation episodes", ...
    "FontName",cfg.fontName,"FontWeight","bold");

exportFigure(fig9,cfg.outputDir,"Fig9_top15_action_distribution",cfg.dpi);

%% =======================================================================
% COMBINED SUMMARY
% ========================================================================

metricNames = {
    "SuccessRatePercent"
    "FinalErrorNorm"
    "FinalMeanAbsoluteError"
    "MSE"
    "NullActionRatio"
    "EASU"
    "ActionEntropyBits"
    "AverageJointVelocity"
};

summaryTable = buildCombinedSummary(experiments,metricNames);
writetable(summaryTable, ...
    fullfile(cfg.outputDir,"combined_evaluation_summary.csv"));

fprintf("\nFigures saved in:\n%s\n",cfg.outputDir);

end

%% =======================================================================
% LOCAL FUNCTIONS
% ========================================================================

function exp = loadExperiment(folder,label,actionFrequencyFile)

folder = string(folder);
episodeFile = fullfile(folder,"evaluation_per_episode.csv");

if ~isfile(episodeFile)
    error("Missing file: %s",episodeFile);
end

T = readtable(episodeFile,"VariableNamingRule","preserve");

requiredVariables = {
    'Episode','FinalErrorNorm','FinalMeanAbsoluteError','MSE', ...
    'SuccessRatePercent','NullActionRatio','EASU', ...
    'ActionEntropyBits','AverageJointVelocity','Status'
};

missingVars = setdiff(requiredVariables,T.Properties.VariableNames);

if ~isempty(missingVars)
    error("The file %s is missing variables: %s", ...
        episodeFile,strjoin(missingVars,", "));
end

T = T(string(T.Status)=="OK",:);

if isempty(T)
    error("No successful episodes found in: %s",episodeFile);
end

actionFile = fullfile(folder,actionFrequencyFile);

if ~isfile(actionFile)
    error("Missing file: %s",actionFile);
end

A = readtable(actionFile,"VariableNamingRule","preserve");

requiredActionVars = {
    'Motor1','Motor2','Motor3','Motor4','Count','Percentage'
};

missingActionVars = setdiff(requiredActionVars,A.Properties.VariableNames);

if ~isempty(missingActionVars)
    error("The file %s is missing variables: %s", ...
        actionFile,strjoin(missingActionVars,", "));
end

exp = struct( ...
    "folder",folder, ...
    "label",label, ...
    "episodes",T, ...
    "actions",A);

end

function plotCleanBoxchart(ax,experiments,variableName,yLabelText,cfg)

hold(ax,"on");

for i = 1:numel(experiments)
    x = experiments(i).episodes.(variableName);
    x = x(isfinite(x));

    xGroup = repmat(i,numel(x),1);

    boxchart(ax,xGroup,x, ...
        "BoxFaceColor",cfg.colors(i,:), ...
        "MarkerColor",cfg.colors(i,:), ...
        "BoxFaceAlpha",0.55, ...
        "WhiskerLineColor",cfg.colors(i,:));
end

hold(ax,"off");

xlim(ax,[0.5 numel(experiments)+0.5]);
xticks(ax,1:numel(experiments));
xticklabels(ax,string({experiments.label}));
xtickangle(ax,15);

ylabel(ax,yLabelText);
grid(ax,"on");
ax.GridAlpha = 0.15;
ax.FontName = cfg.fontName;
ax.FontSize = cfg.fontSize;
box(ax,"on");

end

function plotMeanCI(ax,experiments,variableName,yLabelText,cfg)

means = nan(1,numel(experiments));
ciLow = nan(1,numel(experiments));
ciHigh = nan(1,numel(experiments));

for i = 1:numel(experiments)
    x = experiments(i).episodes.(variableName);
    x = x(isfinite(x));

    means(i) = mean(x);

    if numel(x) > 1
        sem = std(x)/sqrt(numel(x));
        halfWidth = 1.96*sem;
    else
        halfWidth = 0;
    end

    ciLow(i) = halfWidth;
    ciHigh(i) = halfWidth;
end

b = bar(ax,1:numel(experiments),means,0.62, ...
    "FaceColor","flat","EdgeColor","none");

for i = 1:numel(experiments)
    b.CData(i,:) = cfg.colors(i,:);
end

hold(ax,"on");
errorbar(ax,1:numel(experiments),means,ciLow,ciHigh, ...
    "k","LineStyle","none","LineWidth",1.2,"CapSize",8);
hold(ax,"off");

xticks(ax,1:numel(experiments));
xticklabels(ax,string({experiments.label}));
xtickangle(ax,15);
ylabel(ax,yLabelText);

grid(ax,"on");
ax.GridAlpha = 0.15;
ax.FontName = cfg.fontName;
ax.FontSize = cfg.fontSize;
box(ax,"on");

for i = 1:numel(experiments)
    text(ax,i,means(i)+max(ciHigh)*1.4+eps,sprintf("%.3f",means(i)), ...
        "HorizontalAlignment","center", ...
        "FontSize",8, ...
        "FontName",cfg.fontName);
end

end

function concentration = buildPolicyConcentration(experiments)

n = numel(experiments);

Configuration = strings(n,1);
GlobalUniqueActions = nan(n,1);
GlobalCoveragePercent = nan(n,1);
Top1Share = nan(n,1);
Top2Share = nan(n,1);
Top5Share = nan(n,1);
GlobalEntropyBits = nan(n,1);

for i = 1:n
    A = sortrows(experiments(i).actions,"Percentage","descend");

    p = A.Percentage/100;
    p = p(p>0);

    Configuration(i) = string(experiments(i).label);
    GlobalUniqueActions(i) = height(A);
    GlobalCoveragePercent(i) = 100*height(A)/81;
    Top1Share(i) = sum(A.Percentage(1:min(1,height(A))));
    Top2Share(i) = sum(A.Percentage(1:min(2,height(A))));
    Top5Share(i) = sum(A.Percentage(1:min(5,height(A))));
    GlobalEntropyBits(i) = -sum(p.*log2(p));
end

concentration = table( ...
    Configuration,GlobalUniqueActions,GlobalCoveragePercent, ...
    Top1Share,Top2Share,Top5Share,GlobalEntropyBits);

end

function summaryTable = buildCombinedSummary(experiments,metricNames)

rows = table();

for i = 1:numel(experiments)
    for m = 1:numel(metricNames)

        metricName = metricNames{m};
        x = experiments(i).episodes.(metricName);
        x = x(isfinite(x));

        if isempty(x)
            continue;
        end

        q = prctile(x,[25 75]);

        newRow = table( ...
            string(experiments(i).label), ...
            string(metricName), ...
            numel(x), ...
            mean(x), ...
            std(x), ...
            median(x), ...
            q(1), ...
            q(2), ...
            min(x), ...
            max(x), ...
            'VariableNames',{ ...
            'Configuration','Metric','N','Mean','Std', ...
            'Median','Q1','Q3','Minimum','Maximum'});

        rows = [rows;newRow]; %#ok<AGROW>
    end
end

summaryTable = rows;

end

function textValue = actionToString(actionRow)

actionRow = double(actionRow);
textValue = sprintf("[%d %d %d %d]", ...
    actionRow(1),actionRow(2),actionRow(3),actionRow(4));

end

function exportFigure(fig,outputDir,baseName,dpi)

pngFile = fullfile(outputDir,baseName+".png");
pdfFile = fullfile(outputDir,baseName+".pdf");
figFile = fullfile(outputDir,baseName+".fig");

exportgraphics(fig,pngFile,"Resolution",dpi);
exportgraphics(fig,pdfFile,"ContentType","vector");
savefig(fig,figFile);

end
