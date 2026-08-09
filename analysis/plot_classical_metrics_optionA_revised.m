function plot_classical_metrics_optionA_revised()
% Final revised classical-metrics figure.

clear; clc; close all;

%% USER PATHS
cfg.C1.folder = "C:\trainedAgentsProtesisNew\00_oldy\_\26-07-02 18 25 40_State_60_1000_reward_265\BatchEvaluation_R2.6.3_State52_Tracking_20260801_014128";%"C:\CHANGE_THIS\C1_State60_Tracking";
cfg.C2.folder = "C:\trainedAgentsProtesisNew\00_oldy\_\26-07-03 23 51 13_state_52_1000_reward_263\BatchEvaluation_R2.6.3_State52_Tracking_20260730_183051";%"C:\CHANGE_THIS\C2_State52_Tracking";
cfg.C3.folder = "C:\trainedAgentsProtesisNew\00_oldy\_\26-07-04 21 58 34_state_52_1000_reward_270\BatchEvaluation_R2.6.3_State52_Tracking_20260731_225759";%"C:\CHANGE_THIS\C3_State52_TargetFree";


cfg.C1.fullLabel = "State60 + Tracking";
cfg.C2.fullLabel = "State52 + Tracking";
cfg.C3.fullLabel = "State52 + Target-Free";

cfg.C1.shortLabel = "State60";
cfg.C2.shortLabel = "State52-T";
cfg.C3.shortLabel = "State52-TF";

cfg.outputDir = fullfile(pwd, "Paper_Revision_Figures_Improved");
cfg.dpi = 300;
cfg.fontName = "Arial";
cfg.fontSize = 10;
cfg.figureWidthCm = 18;
cfg.figureHeightCm = 7.5;

cfg.colors = [
    0.0000 0.2500 0.9500
    0.9000 0.0500 0.0500
    0.0000 0.5500 0.1200
];

if ~exist(cfg.outputDir, "dir"), mkdir(cfg.outputDir); end

%% Load data
expC1 = loadExperiment(cfg.C1.folder, cfg.C1.fullLabel, cfg.C1.shortLabel);
expC2 = loadExperiment(cfg.C2.folder, cfg.C2.fullLabel, cfg.C2.shortLabel);
expC3 = loadExperiment(cfg.C3.folder, cfg.C3.fullLabel, cfg.C3.shortLabel);
experiments = [expC1, expC2, expC3];

%% Figure
fig = figure("Color","w","Units","centimeters", ...
    "Position",[2 2 cfg.figureWidthCm cfg.figureHeightCm]);

tl = tiledlayout(fig,1,3,"TileSpacing","compact","Padding","compact");

ax1 = nexttile(tl);
plotCleanBoxchart(ax1,experiments,"FinalErrorNorm", ...
    "Final error norm",cfg,[0 3],0:0.5:3);
title(ax1,"(a)","FontWeight","normal","FontName",cfg.fontName);

ax2 = nexttile(tl);
plotCleanBoxchart(ax2,experiments,"FinalMeanAbsoluteError", ...
    "Final mean absolute error",cfg,[0 1.5],0:0.5:1.5);
title(ax2,"(b)","FontWeight","normal","FontName",cfg.fontName);

ax3 = nexttile(tl);
plotCleanBoxchart(ax3,experiments,"MSE", ...
    "Mean squared error",cfg,[0 1],0:0.2:1);
title(ax3,"(c)","FontWeight","normal","FontName",cfg.fontName);

sgtitle(tl,"Classical performance metrics over 300 evaluation episodes", ...
    "FontName",cfg.fontName,"FontWeight","bold");

% annotation(fig,"textbox",[0.35 0.005 0.3 0.04], ...
%     "String","n = 300 episodes per configuration", ...
%     "HorizontalAlignment","center","EdgeColor","none", ...
%     "FontName",cfg.fontName,"FontSize",cfg.fontSize-1);

exportFigure(fig,cfg.outputDir,"Fig5_classical_metrics_optionA_revised",cfg.dpi);

end

function exp = loadExperiment(folder,fullLabel,shortLabel)
folder = string(folder);
episodeFile = fullfile(folder,"evaluation_per_episode.csv");
if ~isfile(episodeFile), error("Missing file: %s",episodeFile); end

T = readtable(episodeFile,"VariableNamingRule","preserve");
requiredVariables = {'FinalErrorNorm','FinalMeanAbsoluteError','MSE','Status'};
missingVars = setdiff(requiredVariables,T.Properties.VariableNames);
if ~isempty(missingVars)
    error("The file %s is missing variables: %s",episodeFile,strjoin(missingVars,", "));
end

T = T(string(T.Status)=="OK",:);
if isempty(T), error("No successful episodes found in: %s",episodeFile); end

exp = struct("folder",folder,"fullLabel",fullLabel, ...
    "shortLabel",shortLabel,"episodes",T);
end

function plotCleanBoxchart(ax,experiments,variableName,yLabelText,cfg,yLimits,yTicks)
hold(ax,"on");
for i = 1:numel(experiments)
    x = experiments(i).episodes.(variableName);
    x = x(isfinite(x));
    if isempty(x), continue; end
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
xticklabels(ax,string({experiments.shortLabel}));
xtickangle(ax,0);
ylabel(ax,yLabelText);
ylim(ax,yLimits);
yticks(ax,yTicks);
grid(ax,"on");
ax.GridAlpha = 0.15;
ax.FontName = cfg.fontName;
ax.FontSize = cfg.fontSize;
box(ax,"on");
end

function exportFigure(fig,outputDir,baseName,dpi)
exportgraphics(fig,fullfile(outputDir,baseName+".png"),"Resolution",dpi);
exportgraphics(fig,fullfile(outputDir,baseName+".pdf"),"ContentType","vector");
savefig(fig,fullfile(outputDir,baseName+".fig"));
end
