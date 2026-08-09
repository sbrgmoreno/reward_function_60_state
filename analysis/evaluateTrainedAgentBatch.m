%% evaluateTrainedAgentBatch.m
% Evaluates one frozen trained agent over multiple independent episodes.
% Reuse the same Env instance so reset.m preserves Opening/Closing alternation
% and shuffled dataset traversal through episodeCounter.

clear; clc;
clear classes;
clear functions;
rehash;

%% USER SETTINGS
agentFile = "C:\trainedAgentsProtesisNew\00_oldy\_\26-07-02 18 25 40_State_60_1000_reward_265\Agent1000.mat";
configurationTag = "R2.6.3_State52_Tracking";
numEvaluationEpisodes = 300;
randomSeed = 2026;
totalActionCount = 81;

timestamp = string(datetime("now","Format","yyyyMMdd_HHmmss"));
outputRoot = fullfile(fileparts(agentFile), ...
    "BatchEvaluation_" + configurationTag + "_" + timestamp);

rng(randomSeed,"twister");

if ~isfile(agentFile)
    error("Agent file not found: %s",agentFile);
end
if ~exist(outputRoot,"dir")
    mkdir(outputRoot);
end

%% Project paths
addpath(genpath('.\src'));
addpath(genpath('.\config'));
addpath(genpath('.\lib'));
addpath(genpath('.\agents'));

%% Load agent
loadedData = load(agentFile);
agent = detectAgentVariable(loadedData);

%% Dataset and environment
configs = configurables();
[emg,glove] = getDataset(configs.dataset,configs.dataset_folder);

envDir = fullfile(outputRoot,"environment_output");
if ~exist(envDir,"dir"), mkdir(envDir); end

% IMPORTANT: create the environment once and reuse it.
env = Env(string(envDir),true,emg,glove);

obsInfo = getObservationInfo(env);
obsDimension = prod(obsInfo.Dimension);
fprintf("Observation dimension: %d\n",obsDimension);
fprintf("Dataset repetitions: %d\n",size(emg,1));

simOpts = rlSimulationOptions( ...
    "MaxSteps",env.maxNumberStepsInEpisodes, ...
    "NumSimulations",1);

%% Preallocate
Episode = (1:numEvaluationEpisodes)';
EpisodeType = strings(numEvaluationEpisodes,1);
RepetitionId = nan(numEvaluationEpisodes,1);
NumSteps = nan(numEvaluationEpisodes,1);
EpisodeReward = nan(numEvaluationEpisodes,1);
FinalErrorNorm = nan(numEvaluationEpisodes,1);
FinalMaxAbsoluteError = nan(numEvaluationEpisodes,1);
FinalMeanAbsoluteError = nan(numEvaluationEpisodes,1);
MeanAbsoluteDistance = nan(numEvaluationEpisodes,1);
MinimumErrorNorm = nan(numEvaluationEpisodes,1);
MSE = nan(numEvaluationEpisodes,1);
SuccessRatePercent = nan(numEvaluationEpisodes,1);
NullActionRatio = nan(numEvaluationEpisodes,1);
UniqueActions = nan(numEvaluationEpisodes,1);
EASU = nan(numEvaluationEpisodes,1);
ActionEntropyBits = nan(numEvaluationEpisodes,1);
AverageJointVelocity = nan(numEvaluationEpisodes,1);
Status = strings(numEvaluationEpisodes,1);
ErrorMessage = strings(numEvaluationEpisodes,1);
allActions = cell(numEvaluationEpisodes,1);

for ep = 1:numEvaluationEpisodes
    fprintf("Episode %d/%d ... ",ep,numEvaluationEpisodes);
    try
        sim(agent,env,simOpts);

        n = min(env.c,env.maxNumberStepsInEpisodes);
        if n < 1
            error("Episode completed without valid steps.");
        end

        NumSteps(ep) = n;
        EpisodeType(ep) = string(env.episodeType);
        RepetitionId(ep) = env.repetitionId;

        r = validVector(env.rewardLog,n);
        EpisodeReward(ep) = sum(r,"omitnan");

        meanDist = validVector(env.meanDistLog,n);
        mseStep = validVector(env.mseLog,n);
        successStep = validVector(env.successLog,n);
        errNorm = validVector(env.errNormLog,n);

        MeanAbsoluteDistance(ep) = mean(meanDist,"omitnan");
        MSE(ep) = mean(mseStep,"omitnan");
        SuccessRatePercent(ep) = 100*mean(successStep,"omitnan");
        MinimumErrorNorm(ep) = min(errNorm,[],"omitnan");
        FinalErrorNorm(ep) = lastFinite(errNorm);

        q = validMatrix(env.qLog,n);
        qRef = validMatrix(env.qRefLog,n);
        validQRows = all(isfinite(q),2) & all(isfinite(qRef),2);
        if any(validQRows)
            qValid = q(validQRows,:);
            qRefValid = qRef(validQRows,:);
            finalAbsErr = abs(qRefValid(end,:) - qValid(end,:));
            FinalMaxAbsoluteError(ep) = max(finalAbsErr);
            FinalMeanAbsoluteError(ep) = mean(finalAbsErr);
        end

        actions = validMatrix(env.aRawLog,n);
        actions = actions(all(isfinite(actions),2),:);
        allActions{ep} = actions;
        if ~isempty(actions)
            NullActionRatio(ep) = mean(all(actions==0,2));
            [~,~,actionIds] = unique(actions,"rows","stable");
            counts = accumarray(actionIds,1);
            p = counts./sum(counts);
            UniqueActions(ep) = numel(counts);
            EASU(ep) = UniqueActions(ep)/totalActionCount;
            ActionEntropyBits(ep) = -sum(p.*log2(p));
        end

        dq = validMatrix(env.dqLog,n);
        if any(isfinite(dq),"all")
            AverageJointVelocity(ep) = mean(abs(dq),"all","omitnan");
        end

        Status(ep) = "OK";
        fprintf("OK (%d steps, rep %d, %s)\n",n,RepetitionId(ep),EpisodeType(ep));
    catch ME
        Status(ep) = "FAILED";
        ErrorMessage(ep) = string(ME.message);
        warning("Episode %d failed: %s",ep,ME.message);
    end

    resultsTable = table(Episode,EpisodeType,RepetitionId,NumSteps,EpisodeReward, ...
        FinalErrorNorm,FinalMaxAbsoluteError,FinalMeanAbsoluteError, ...
        MeanAbsoluteDistance,MinimumErrorNorm,MSE,SuccessRatePercent, ...
        NullActionRatio,UniqueActions,EASU,ActionEntropyBits, ...
        AverageJointVelocity,Status,ErrorMessage);

    save(fullfile(outputRoot,"evaluation_incremental.mat"), ...
        "resultsTable","allActions","agentFile","configurationTag", ...
        "numEvaluationEpisodes","randomSeed","obsDimension","configs","-v7.3");
    writetable(resultsTable,fullfile(outputRoot,"evaluation_per_episode_incremental.csv"));
end

resultsTable = table(Episode,EpisodeType,RepetitionId,NumSteps,EpisodeReward, ...
    FinalErrorNorm,FinalMaxAbsoluteError,FinalMeanAbsoluteError, ...
    MeanAbsoluteDistance,MinimumErrorNorm,MSE,SuccessRatePercent, ...
    NullActionRatio,UniqueActions,EASU,ActionEntropyBits, ...
    AverageJointVelocity,Status,ErrorMessage);

validResults = resultsTable(resultsTable.Status=="OK",:);
if isempty(validResults)
    error("No episode was evaluated successfully.");
end

metricNames = ["EpisodeReward","FinalErrorNorm","FinalMaxAbsoluteError", ...
    "FinalMeanAbsoluteError","MeanAbsoluteDistance","MinimumErrorNorm", ...
    "MSE","SuccessRatePercent","NullActionRatio","UniqueActions","EASU", ...
    "ActionEntropyBits","AverageJointVelocity"];

summaryTable = buildSummary(validResults,metricNames);
summaryTable.Configuration = repmat(configurationTag,height(summaryTable),1);
summaryTable = movevars(summaryTable,"Configuration","Before",1);

writetable(resultsTable,fullfile(outputRoot,"evaluation_per_episode.csv"));
writetable(summaryTable,fullfile(outputRoot,"evaluation_summary.csv"));
save(fullfile(outputRoot,"evaluation_batch.mat"), ...
    "resultsTable","validResults","summaryTable","allActions", ...
    "agentFile","configurationTag","numEvaluationEpisodes", ...
    "randomSeed","obsDimension","configs","-v7.3");

fprintf("\nEvaluation complete: %d/%d successful episodes.\n", ...
    height(validResults),numEvaluationEpisodes);
fprintf("Output folder:\n%s\n",outputRoot);
disp(summaryTable);

%% Local functions
function agent = detectAgentVariable(loadedData)
    candidates = {'agent','saved_agent','agentToSave','trainedAgent'};
    for k = 1:numel(candidates)
        if isfield(loadedData,candidates{k})
            agent = loadedData.(candidates{k});
            fprintf("Detected agent variable: %s\n",candidates{k});
            return;
        end
    end
    disp(fieldnames(loadedData)');
    error("No recognized trained-agent variable was found.");
end

function x = validVector(x,n)
    x = x(:);
    n = min(n,numel(x));
    x = x(1:n);
end

function x = validMatrix(x,n)
    if isempty(x)
        x = nan(0,0);
        return;
    end
    n = min(n,size(x,1));
    x = x(1:n,:);
end

function value = lastFinite(x)
    idx = find(isfinite(x),1,"last");
    if isempty(idx), value = NaN; else, value = x(idx); end
end

function summaryTable = buildSummary(T,metricNames)
    nMetrics = numel(metricNames);
    Metric = strings(nMetrics,1);
    N = zeros(nMetrics,1);
    Mean = nan(nMetrics,1);
    Std = nan(nMetrics,1);
    Median = nan(nMetrics,1);
    Q1 = nan(nMetrics,1);
    Q3 = nan(nMetrics,1);
    Minimum = nan(nMetrics,1);
    Maximum = nan(nMetrics,1);

    for i = 1:nMetrics
        Metric(i) = metricNames(i);
        x = T.(metricNames(i));
        x = x(isfinite(x));
        N(i) = numel(x);
        if isempty(x), continue; end
        Mean(i) = mean(x);
        Std(i) = std(x);
        Median(i) = median(x);
        q = prctile(x,[25 75]);
        Q1(i) = q(1);
        Q3(i) = q(2);
        Minimum(i) = min(x);
        Maximum(i) = max(x);
    end

    summaryTable = table(Metric,N,Mean,Std,Median,Q1,Q3,Minimum,Maximum);
end
