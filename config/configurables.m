function paramsV = configurables(field)
%CONFIGURABLES Returns the configurable variables of training/evaluation.
%
% configurables() returns the complete configuration structure.
% configurables(field) returns one specific field.
%
% IMPORTANT:
% - Agent hyperparameters are defined in the corresponding agent file.
% - Change executionMode to switch safely between training and evaluation.
% - Because this function uses a persistent variable, after changing this
%   file execute:
%
%       clear classes;
%       clear functions;
%       rehash;
%
%{
Laboratorio de Inteligencia y Vision Artificial
ESCUELA POLITECNICA NACIONAL
Quito - Ecuador

Original author: ztjona!
jonathan.a.zea@ieee.org

"I find that I don't understand things unless I try to program them."
- Donald E. Knuth

12 August 2021
%}

%% Avoid duplicated initialization
persistent params

if ~isempty(params)
    if nargin == 1
        if isfield(params, field)
            paramsV = params.(field);
        else
            error("configurables:FieldNotFound", ...
                "Configuration field '%s' was not found.", field);
        end
    elseif nargin == 0
        paramsV = params;
    else
        error("configurables:InvalidInput", ...
            "Use configurables() or configurables(field).");
    end
    return;
end

%% ================================================================
%  EXECUTION MODE: CHANGE ONLY THIS LINE
%
%  Available modes:
%
%  "training"
%       Trains an agent.
%       - run_training = true
%       - prerecorded EMG/glove
%       - current training hardware/simulation configuration
%       - saves episode logs
%       - does not save evaluation plots
%
%  "evaluation"
%       Standard evaluation, for example 50 episodes.
%       - run_training = false
%       - prerecorded EMG/glove
%       - simulated prosthesis
%       - saves episode logs
%       - saves plot_episode and plot_episode2
%
%  "batch_evaluation"
%       Statistical evaluation, for example 300 episodes.
%       - run_training = false
%       - prerecorded EMG/glove
%       - simulated prosthesis
%       - does not save every episode MAT file
%       - does not save hundreds of figures
%
%  IMPORTANT:
%  The trained agent, stateLength, calculateState, observation definition,
%  reward function and action space must correspond to the experiment.
%% ================================================================

params.executionMode = "training";

validModes = ["training", "evaluation", "batch_evaluation"];

if ~any(params.executionMode == validModes)
    error("configurables:InvalidExecutionMode", ...
        "Invalid executionMode '%s'. Valid modes: %s.", ...
        params.executionMode, strjoin(validModes, ", "));
end

%% Episode
params.returnHomeAtEndEpisode = true;
params.maxNumberStepsInEpisodes = 100;
params.episodeDuration = 5;
params.period = 0.1;
params.verbose = true;

%% Actions
params.actionGain = 1.0;

% Action-space alternatives
% params.actionMode = "global_3";
params.actionMode = "full_81";
% params.actionMode = "single_motor_9";
% params.actionMode = "hybrid_17";
% params.actionMode = "structured_25";
% params.actionMode = "structured_23";

params.unifyActions = false;
params.speeds = [140, 100, 160, 70];
params.rf_modify_actions = true;

%% ================================================================
%  MODE-DEPENDENT CONFIGURATION
%% ================================================================

switch params.executionMode

    case "training"
        params.run_training = true;

        % Training source/devices
        params.usePrerecorded = true;

        % Preserve the behavior of the current training configuration.
        % true  -> simulated prosthesis
        % false -> hardware/real-time prosthesis path
        params.simMotors = true;%false;

        params.connect_glove = false;

        % Saving behavior
        params.flagSaveTraining = true;
        params.saveEpisodeLogs = true;
        params.saveEvaluationPlots = false;

        % Simulation options are not used for training.
        params.simOpts = [];

    case "evaluation"
        params.run_training = false;

        % Evaluation with prerecorded data and simulated prosthesis
        params.usePrerecorded = true;
        params.simMotors = true;
        params.connect_glove = false;

        % Standard evaluation: preserve episode data and figures
        params.flagSaveTraining = false;
        params.saveEpisodeLogs = true;
        params.saveEvaluationPlots = true;

        params.simOpts = rlSimulationOptions( ...
            "MaxSteps", params.maxNumberStepsInEpisodes, ...
            "NumSimulations", 50, ...
            "StopOnError", "on", ...
            "UseParallel", false);

    case "batch_evaluation"
        params.run_training = false;

        % Statistical evaluation with prerecorded data
        params.usePrerecorded = true;
        params.simMotors = true;
        params.connect_glove = false;

        % The batch evaluator already stores incremental and final results.
        params.flagSaveTraining = false;
        params.saveEpisodeLogs = false;
        params.saveEvaluationPlots = false;

        % The dedicated evaluator performs the external episode loop.
        params.simOpts = rlSimulationOptions( ...
            "MaxSteps", params.maxNumberStepsInEpisodes, ...
            "NumSimulations", 1, ...
            "StopOnError", "on", ...
            "UseParallel", false);
end

%% Training options
if params.run_training
    params.RLtrainingOptions = rlTrainingOptions( ...
        "MaxEpisodes", 1000, ...
        "MaxStepsPerEpisode", params.maxNumberStepsInEpisodes, ...
        "StopTrainingCriteria", "AverageReward", ...
        "StopTrainingValue", 600, ...
        "SaveAgentCriteria", "EpisodeFrequency", ...
        "SaveAgentValue", 100, ...
        "Plots", "training-progress");
else
    params.RLtrainingOptions = [];
end

%% Resume training / evaluation
if params.run_training
    % true: train a new agent
    % false: continue from a previous checkpoint
    params.newTraining = true;
else
    % Evaluation always loads an already trained agent.
    params.newTraining = false;
end

if ~params.newTraining
    % This path is used by project interfaces that load the agent from
    % configurables.m. The dedicated batch evaluator can use its own
    % agentFile variable instead.
    params.agentFile = ...
        "C:\trainedAgentsProtesisNew\00_oldy\_\26-06-25 19 4 53_State_56_20000\Agent20000.mat";

    params.agent_id = "State60_R265_full81_1000ep_instrumented";
end

%% Dataset or real devices
if params.usePrerecorded
    % Available datasets:
    % {"BLANCA","CECILIA","DENIS","EMILIA","GABI","GABRIEL", ...
    %  "IVANNA","JOE","JONATHAN","KHAROL","MATEO","SANDRA"}

    params.dataset = "DENIS";
    params.dataset_folder = ".\data\datasets\Denis Dataset\";
else
    params.comUNO = "COM6";
    params.comGlove = "COM4";
end

%% Reward
params.rewardType = "legacy_distanceRewarding";

params.reward_function = @(env, action, observation) ...
    rewardFunctionSelector(env, params.rewardType, action, observation);

%% Saving
params.agents_directory = @(agent_id, variant) ...
    fullfile("C:\", "trainedAgentsProtesisNew", agent_id, variant, ...
    string(datetime("now", "Format", "yy-MM-dd HH m s")));

params.episode_folder = "";
params.episode_save_freq = 1;

%% Feature extraction and normalization
fileCS = ".\config\normValues.mat";
bars = load(fileCS, "C", "S");

params.norm.C = bars.C;
params.norm.S = bars.S;

params.fGetFeatures = @(x) ...
    getWmoosFeatures(x, params.norm.C, params.norm.S);

%% Encoder/glove normalization
params.encoder2state_scale = @(x) ...
    x ./ [26500 11500 8500 9000]';

params.flexJoined_scale = @(x) ...
    x ./ [4092 2046 1023 2046];

%% Observation/state
params.numEMGFeatures = 40;

% Current experiment:
% State52 = 40 EMG + 4 q + 4 err + 4 dq
params.stateLength = 60;   %diferentes numeros para la entrada en el estado

params.encodersLimits = [-2000 30000];
params.EMGFeaturesLimits = [-inf inf];

%% Return requested output
if nargin == 1
    if isfield(params, field)
        paramsV = params.(field);
    else
        error("configurables:FieldNotFound", ...
            "Configuration field '%s' was not found.", field);
    end
elseif nargin == 0
    paramsV = params;
else
    error("configurables:InvalidInput", ...
        "Use configurables() or configurables(field).");
end

end



% function paramsV = configurables(field)
% %configurables() returns a struct with the configurable variables of
% %training and environment. In every experiment these fields possibly
% %change, and thus must be stored in disk. Note that parameters of the agent
% %are defined in the corresponding agent file.
% %configurables(field) returns a specific variable from the struct.
% % IMPORTANT:
% %* Some configurations are defined only under some scenarios.
% %* Fields are unpacked in the required locations.
% %* This file is intended for configuration and hyperparameters calibration.
% %* In general, if required, check every @Class to a fully understand of the
% %parameters. Recommended to change only COM ports, be careful changing the
% %rest of parameters.
% %
% 
% %{
% Laboratorio de Inteligencia y Visión Artificial
% ESCUELA POLITÉCNICA NACIONAL
% Quito - Ecuador
% 
% autor: ztjona!
% jonathan.a.zea@ieee.org
% 
% "I find that I don't understand things unless I try to program them."
% -Donald E. Knuth
% 
% 12 August 2021
% 
% 
% %}
% 
% %% avoiding duplicated initialization
% persistent params
% 
% if ~isempty(params)
%     if nargin == 1
%         if isfield(params, field)
%             paramsV = params.(field);
%         else
%             warning('field %s not found', field)
%             paramsV = params;
%         end
%     elseif nargin == 0
%         paramsV = params;
%     end
%     return;
% end
% 
% 
% %% Episode
% 
% % --- NOTE: removed
% % when true, calls goHomePostion(...) at the end of every episode
%  params.returnHomeAtEndEpisode = true; % important with sims
% % params.returnHomeAtEndEpisode = false; %train RT
% 
% params.maxNumberStepsInEpisodes = 100; %50;% max buffer in episode
% 
% % When using prerecorded, waits till data is exhausted, ignores episode
% % duration.
% params.episodeDuration = 5; % Denis dataset has up to 5 seconds of data
% 
% params.period = 0.1; %0.2; % reading time
% 
% params.verbose = true;  % print every statement verbose
% 
% 
% 
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% PROBAR CON SPEED %%%%%%%%%%%%%%%%%%%%%%%%%
% params.actionGain = 1.0;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% ESPACIO DE ACCIONES DE 9 %%%%%%%%%%%%%%%%%%%%%%%%%
% %params.actionMode = "global_3"; %3 acciones
% params.actionMode = "full_81"; %81 actions
% %params.actionMode = "single_motor_9";
% %params.actionMode = "hybrid_17"; %*** mejor comportamiento hasta
% %04-04-2026
% %params.actionMode = "structured_25";
% %params.actionMode = "structured_23";
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% 
% %% Simulate or train
% % when ``run_training`` is true, the environment trains the agent.
% % when false, only uses the agent (simulation aka evaluation). Some configs
% % are defined depending on the value of ``run_training``.
% params.run_training = true;   %ENTRENAMIENTO!!!!!!
% %params.run_training = false;   %EALUACION!!!!!!!!!
% 
% 
% % --- sim options
% if ~params.run_training
% 
%     params.simOpts = rlSimulationOptions('MaxSteps', 50,... %500 default    5000
%         'NumSimulations', 50, ... %default 1     50
%         'StopOnError', 'on', ...%default on
%         'UseParallel', false ...%default false
%         );
% else
%     params.RLtrainingOptions = rlTrainingOptions(...
%     'MaxEpisodes', 5000,... % 5500 + 4500 = 10000 acumulados
%     'MaxStepsPerEpisode', params.maxNumberStepsInEpisodes,...
%     'StopTrainingCriteria',"AverageReward",...
%     'StopTrainingValue', 600,...
%     'SaveAgentCriteria','EpisodeFrequency', ...
%     'SaveAgentValue', 500, ...
%     'Plots',"training-progress" ...
%     );
% end
% 
% 
% %% RESUME TRAINING
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%new training %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% if params.run_training
% 
%     % true to start a new training, false to continue training from a
%     % previous agent.
%     params.newTraining = true;
%     %params.newTraining = false;
% else
%      params.newTraining = false;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %% RESUME TRAINING
% %params.newTraining = false;   % continuar desde agente entrenado
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% % --- resuming training or evaluation
% if ~params.newTraining
% 
%     params.agentFile = ...
%         "C:\trainedAgentsProtesisNew\00_oldy\_\26-06-25 19 4 53_State_56_20000\Agent20000.mat";
%     params.agent_id = 'best'; %'QRDQN_v6';%'best'; % or name
%     % params.agentFile = ...
%     %     ".\trainedAgents\Agent3.mat";
%     % params.agent_id = 'random'; % or name
%     params.agent_id = 'resume_v263_5500_to_10000';
% end
% 
% 
% %% Hardware and devices
% if params.run_training
%     % --- only applicable in training
% 
%     % when ``usePrerecorded`` true, loads a dataset (EMG and glove).
%     % Otherwise uses real devices (EMG y/o glove).
%     params.usePrerecorded = true;
%     %params.usePrerecorded = false;
% 
%     % use simulator of the prosthesis
%     % params.simMotors = true; % run with simulated objects
%     params.simMotors = false; % run in hardware/RT
% 
%     % when not using prerecordings connects and reads the real glove
%     params.connect_glove = false;% for evaluation with glove ref
%     % params.connect_glove = true; %execute RT, uses shallow fake glove
% else
%     % --- only applicable in evaluation|sim
%     params.usePrerecorded = true;
%     params.simMotors = true;
%     params.connect_glove = false; % not need to be defined in evaluation
% end
% 
% if params.usePrerecorded
%     % --- loading dataset
% 
%     % params.dataset = "jona_2022"; % it can be a single name
%     % everybody together
%     % params.dataset = {"BLANCA", "CECILIA", "DENIS", "EMILIA", "GABI", "GABRIEL", "IVANNA", "JOE", "JONATHAN", "KHAROL", "MATEO", "SANDRA"}; % or a cell of names.
%      params.dataset = "DENIS";
%     % params.dataset = "GABRIEL";
%     % params.dataset = "MATEO";
%     % params.dataset = "EMILIA";
%     % params.dataset = "IVANNA";
%     % params.dataset = "CECILIA";
%     % params.dataset = "GABI";
%     % params.dataset = "JONATHAN";
%     params.dataset_folder = '.\data\datasets\Denis Dataset\';
% else
% 
%     % --- Connection devices Prosthesis
%     params.comUNO = "COM6"; % prosthesis device
%     params.comGlove = "COM4"; % glove
% end
% 
% 
% %% rewarding
% % parameters of the corresponding reward functions are defined inside it.
% params.rewardType = 'legacy_distanceRewarding';% the choosen one
% % rewardType = 'discreteDir1ectionalRewarding'; % not good
% % rewardType = 'pureDistanceRewarding'; % not good
% 
% params.reward_function = @(env, action, observation) ...
%     rewardFunctionSelector(env, params.rewardType, action, observation);
% 
% 
% %% Actions
% % when true only 1 action for all motors,
% % when false, each motor has an action
% params.unifyActions = false; %MANTENER EN FALSE
% 
% % params.speeds = [170, 170, 255, 170]; % little, idx, thumb, mid
% params.speeds = [140, 100, 160, 70] ;%[140, 100, 160, 70]        %100* [1, 1, 1, 1]; % little, idx, thumb, mid %params.speeds = 100* [1, 1, 1, 1];
% 
% % clipping
% % when true, the reward function can limit, modify or clip the action.
% % to achieve this, the reward function is calculated BEFORE applying the action.
% % when false, the reward function is calculated AFTER applying the action.
% params.rf_modify_actions = true;
% 
% %% Saving
% 
% % saves information about the training and episode info.
% params.flagSaveTraining = true;
% % params.flagSaveTraining = false;
% 
% % saving agent progress locally as backup, not in onedrive for overhead.
% params.agents_directory = @(agent_id, variant)(fullfile("C:\", ...
%     "trainedAgentsProtesisNew", agent_id, variant, ...
%     string(datetime("now","Format", "yy-MM-dd HH m s"))));
% 
% 
% % !!!!!!!!Guardar logs con saveEpisodesLogs
% params.saveEpisodeLogs = true;
% 
% % params para no guaradar imagenes en la evaluacion%%%%%%%%%%%%%%%%%%%
% params.saveEvaluationPlots = false;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% params.episode_folder = "";
% 
% params.episode_save_freq = 1; % 1 saves every episode.
% 
% 
% % feature extraction
% % normalization of EMG features
% fileCS = ".\config\normValues.mat";
% bars = load (fileCS,"C","S");
% params.norm.C = bars.C;
% params.norm.S = bars.S;
% params.fGetFeatures = @(x)getWmoosFeatures(x,params.norm.C, params.norm.S);
% 
% %
% %% Normalization///////////
% 
% % encoder in state
% params.encoder2state_scale = @(x) x./[26500 11500 8500 9000]'; % used to norm state
% % scale factor must be column vector
% 
% % Normalization of 
% %   * flexion after encoder converted
% %   * flexion of the reduced glove
% % scale factor must be row vector
% params.flexJoined_scale = @(x) x./[4092 2046 1023 2046];
% 
% %%Para
% % Parameters that affect getObservationInfo()
% params.numEMGFeatures = 40;
% params.stateLength = 52; %88; %56; %52; %56; %48; %EMG, q, dq; % 52; % 40 EMG + 4 q + 4 err + 4 dq 48; % 40 EMG + 4 q + 4 err %params.stateLength = 44; % num state features: EMG features + motors
% 
% % -- Cinematic info: Encoder
% % max unreachable limits, uses the limit of the ring|little
% % probably not used by the RL matlab toolbox
% params.encodersLimits = [-2000 30000];
% 
% % -- EMG info
% params.EMGFeaturesLimits = [-inf inf];
% 
% 
% 
% % Getting specific field
% if nargin == 1
%     %     if nargin == 1 && isfield(params, field)
%     if isfield(params, field)
%         paramsV = params.(field);
%     else
%         error('in property %s', field)
%     end
% elseif nargin == 0
%     paramsV = params;
% end
