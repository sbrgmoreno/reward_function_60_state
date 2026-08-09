function InitialObservation = reset(this)

%% ============================================================
%  CONFIGURACION DE EVALUACION Y GUARDADO DE PLOTS
%
%  - En entrenamiento no guarda plots.
%  - En evaluacion guarda plots solo si:
%       saveEvaluationPlots = true
%
%  Para evaluaciones masivas (por ejemplo, 300 episodios), usar:
%       paramsV.run_training = false;
%       paramsV.saveEvaluationPlots = false;
%% ============================================================

try
    cfg = configurables();
    runTraining = cfg.run_training;

    if isfield(cfg, "saveEvaluationPlots")
        saveEvaluationPlots = cfg.saveEvaluationPlots;
    else
        % Mantiene el comportamiento anterior si el campo no existe.
        saveEvaluationPlots = true;
    end
catch ME
    warning( ...
        'Env:ResetEvaluationConfig', ...
        'No se pudo leer la configuracion de evaluacion: %s', ...
        ME.message);

    runTraining = true;
    saveEvaluationPlots = false;
end

%% ============================================================
%  GUARDAR PLOTS DEL EPISODIO ANTERIOR SOLO EN EVALUACION
%
%  IMPORTANTE:
%  - Debe ejecutarse ANTES de limpiar los logs.
%  - No guarda plots durante entrenamiento.
%  - En evaluacion guarda:
%       plot_episode  -> prediccion/glove/motores
%       plot_episode2 -> MYO/glove/motores
%% ============================================================

if ~runTraining && saveEvaluationPlots && this.episodeCounter > 0
    try
        plot_episode(this);
    catch ME
        warning( ...
            'Env:PlotEpisodeFailed', ...
            'No se pudo ejecutar plot_episode en episodio %d: %s', ...
            this.episodeCounter, ME.message);
    end

    try
        plot_episode2(this);
    catch ME
        warning( ...
            'Env:PlotEpisode2Failed', ...
            'No se pudo ejecutar plot_episode2 en episodio %d: %s', ...
            this.episodeCounter, ME.message);
    end
end

%% ============================================================
%  INICIO NORMAL DEL RESET
%% ============================================================

this.episodeTimestamp(1) = this.episodeTic.toc(this.c);
this.episodeCounter = this.episodeCounter + 1;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Reiniciar la causa de terminacion del nuevo episodio
this.terminationReason = "";
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% Logs generales del episodio
this.encoderLog = cell(this.maxNumberStepsInEpisodes, 1);
this.encoderAdjustedLog = cell(this.maxNumberStepsInEpisodes, 1);
this.actionLog = nan(this.maxNumberStepsInEpisodes, 4);
this.actionSatLog = nan(this.maxNumberStepsInEpisodes, 4);
this.rewardLog = nan(this.maxNumberStepsInEpisodes, 1);

%% Reward component logs
this.rewardProgressLog  = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardAgreementLog = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardWrongDirLog  = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardNearLog      = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardSuccessLog   = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardEffortLog    = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardOscLog       = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardDeadZoneLog  = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardRawLog       = nan(this.maxNumberStepsInEpisodes, 1);
this.rewardClippedLog   = nan(this.maxNumberStepsInEpisodes, 1);
this.isClippedLog       = false(this.maxNumberStepsInEpisodes, 1);

%% Per-step metric logs
this.meanDistLog    = nan(this.maxNumberStepsInEpisodes, 1);
this.mseLog         = nan(this.maxNumberStepsInEpisodes, 1);
this.successLog     = nan(this.maxNumberStepsInEpisodes, 1);
this.nearSuccessLog = nan(this.maxNumberStepsInEpisodes, 1);

%% Otros logs
this.rewardIndividualLog = cell(this.maxNumberStepsInEpisodes, 4);
this.emgLog = cell(this.maxNumberStepsInEpisodes, 1);
this.flexConvertedLog = cell(this.maxNumberStepsInEpisodes, 1);

%% Sensitivity logs
this.qLog          = nan(this.maxNumberStepsInEpisodes, 4);
this.qRefLog       = nan(this.maxNumberStepsInEpisodes, 4);
this.dqLog         = nan(this.maxNumberStepsInEpisodes, 4);
this.aRawLog       = nan(this.maxNumberStepsInEpisodes, 4);
this.aAppliedLog   = nan(this.maxNumberStepsInEpisodes, 4);
this.dirAgreeLog   = nan(this.maxNumberStepsInEpisodes, 4);
this.effectNormLog = nan(this.maxNumberStepsInEpisodes, 1);
this.errNormLog    = nan(this.maxNumberStepsInEpisodes, 1);

%% Encoder diagnostic logs
this.dErrLog          = nan(this.maxNumberStepsInEpisodes, 1);
this.encRawLog        = nan(this.maxNumberStepsInEpisodes, 4);
this.encEffectNormLog = nan(this.maxNumberStepsInEpisodes, 1);

%% Offset y estados iniciales del episodio
this.qRefOffset = zeros(1,4);
this.q0Episode = zeros(1,4);
this.qRef0Episode = zeros(1,4);

%% Reiniciar memorias del estado
this.prevQ = [];
this.prevQrefPred = [];
this.stateHist = [];

% State60: en S0 no existe una accion anterior
this.prevAction = zeros(4,1);

%% Return home
if this.returnHomeAtEndEpisode
    drawnow

    if this.episodeType == EpisodeType.Closing
        this.log("Reseting: going home");

        drawnow
        completed = this.prosthesis.goHomePosition();
        drawnow

        assert(completed, ...
            "ERROR in reseting env. Prosthesis could not go home position");

        this.log("Reseted: at home");
    end
end

%% ============================================================
%  CARGA DE DATOS PREGRABADOS
%% ============================================================

if this.usePrerecorded

    if this.episodeType == EpisodeType.Closing
        this.episodeType = EpisodeType.Opening;
        side = 2;

        this.prosthesis.closeHand();
    else
        this.episodeType = EpisodeType.Closing;

        % Se genera un nuevo orden aleatorio al completar un ciclo
        % de apertura/cierre sobre todas las repeticiones.
        if mod(this.episodeCounter, 2*this.sizeDataset) == 1
            this.episodes_shuffled = randperm(this.sizeDataset);
        end

        side = 1;
    end

    i = mod(this.episodeCounter, 2*this.sizeDataset);

    if i == 0
        j = this.sizeDataset;
    else
        j = floor((i + 1)/2);
    end

    this.repetitionId = this.episodes_shuffled(j);

    emg = this.emgSet{this.repetitionId, side};
    g   = this.gloveSet{this.repetitionId, side};

    this.myo = RecordedMyo(emg);
    this.glove = RecordedGlove(g);
    this.emgLength = size(emg,1);
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %inicializacion del guante
    this.gloveLength = size(g,1);
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    this.log(sprintf( ...
        '\n------------New Episode: %04d-------', ...
        this.episodeCounter));

    this.log(sprintf( ...
        'using rep: %d, hand %s, emg sz: %d, g. sz: %d', ...
        this.repetitionId, char(string(this.episodeType)), ...
        this.emgLength, this.gloveLength));
end

drawnow

%% Reset timing
if this.wait_in_step
    this.period_realTic = tic;
    this.episode_realTic = tic;
end

%% ============================================================
%  REINICIO ROBUSTO DE BUFFERS Y LECTURA INICIAL
%% ============================================================

MAX_TRIES = 10;
gotData = false;

for attempt = 1:MAX_TRIES

    this.glove.resetBuffer();
    this.myo.resetBuffer();
    this.prosthesis.resetBuffer();

    drawnow
    this.periodTic.tic();

    if this.episodeType == EpisodeType.Opening
        this.prosthesis.closeHand();
        this.episodeTic.toc(10000);
        this.prosthesis.read();
        this.prosthesis.stop();
    else
        this.prosthesis.resetBuffer();
    end

    drawnow
    this.log("Reseting: waiting for buffer data");

    if this.usePrerecorded
        % En modo pregrabado no se espera tiempo real.
        emg = this.myo.readEmg(this.period);
        flexData = this.glove.read(this.period);
    else
        if this.wait_in_step
            this.period_realTic = tic;

            while toc(this.period_realTic) < this.period
                drawnow
            end
        else
            while this.periodTic.toc() < this.period
                drawnow
            end
        end

        emg = this.myo.readEmg();
        flexData = this.glove.read();
    end

    this.log("Reseting: reading hardware");
    motorData = this.prosthesis.read();

    if ~isempty(flexData) && ~isempty(emg)
        gotData = true;
        break
    else
        warning( ...
            'Env:ResetMissingData', ...
            'Reset: no llegaron datos completos (intento %d/%d).', ...
            attempt, MAX_TRIES);

        pause(0.05);
    end
end

if ~gotData
    error( ...
        'Env:ResetTimeout', ...
        ['RESET TIMEOUT: no llegaron EMG/flex despues de %d intentos. ' ...
         'Revisa RecordedMyo, RecordedGlove y period.'], ...
        MAX_TRIES);
end

%% Store initial data
this.emg = emg;
this.motorData = motorData;
this.flexData = flexData;

disp("motor data start")
disp(motorData);
disp("motor data end")

this.log(sprintf( ...
    'encoder\t[%d %d %d %d]', ...
    motorData(end,1), ...
    motorData(end,2), ...
    motorData(end,3), ...
    motorData(end,4)));

this.log(sprintf( ...
    'EmgSize %d. motorSize %d. glove size %d', ...
    size(emg, 1), ...
    size(motorData, 1), ...
    size(flexData, 1)));

drawnow

%% ============================================================
%  CALCULO DEL ESTADO INICIAL
%% ============================================================

this.log('Reseted: Calculated initial state');
this.log('Starts episode________');

assert(~isempty(emg), "EMG empty in reset");

this.State = this.calculateState(emg, motorData);
InitialObservation = this.State;

%% Start new episode timing
drawnow

this.episodeTimestamp(2) = this.episodeTic.toc();
this.periodTic.tic();
this.episodeTic.tic();

if this.wait_in_step
    this.period_realTic = tic;
    this.episode_realTic = tic;
end

% %% ============================================================
% %  FORMATO DE LOGS ESPERADO POR step.m
% %% ============================================================
% 
% this.meanDistLog = NaN(1, this.maxNumberStepsInEpisodes);
% this.mseLog      = NaN(1, this.maxNumberStepsInEpisodes);
% this.successLog  = NaN(1, this.maxNumberStepsInEpisodes);
% this.dErrLog     = NaN(1, this.maxNumberStepsInEpisodes);

%% Synchronize timing counters
this.episodeTic.tic();
this.periodTic.tic();
this.prosthesis.resetBuffer();

%% Reiniciar contador y bandera de finalizacion
this.c = 0;
this.isDone = false;

end





% function InitialObservation = reset(this)
% 
% %% ============================================================
% %  CONFIGURACION DE EVALUACION Y GUARDADO DE PLOTS
% %
% %  - En entrenamiento no guarda plots.
% %  - En evaluacion guarda plots solo si:
% %       saveEvaluationPlots = true
% %
% %  Para evaluaciones masivas (por ejemplo, 300 episodios), usar:
% %       paramsV.run_training = false;
% %       paramsV.saveEvaluationPlots = false;
% %% ============================================================
% 
% try
%     cfg = configurables();
%     runTraining = cfg.run_training;
% 
%     if isfield(cfg, "saveEvaluationPlots")
%         saveEvaluationPlots = cfg.saveEvaluationPlots;
%     else
%         % Mantiene el comportamiento anterior si el campo no existe.
%         saveEvaluationPlots = true;
%     end
% catch ME
%     warning( ...
%         'Env:ResetEvaluationConfig', ...
%         'No se pudo leer la configuracion de evaluacion: %s', ...
%         ME.message);
% 
%     runTraining = true;
%     saveEvaluationPlots = false;
% end
% 
% %% ============================================================
% %  GUARDAR PLOTS DEL EPISODIO ANTERIOR SOLO EN EVALUACION
% %
% %  IMPORTANTE:
% %  - Debe ejecutarse ANTES de limpiar los logs.
% %  - No guarda plots durante entrenamiento.
% %  - En evaluacion guarda:
% %       plot_episode  -> prediccion/glove/motores
% %       plot_episode2 -> MYO/glove/motores
% %% ============================================================
% 
% if ~runTraining && saveEvaluationPlots && this.episodeCounter > 0
%     try
%         plot_episode(this);
%     catch ME
%         warning( ...
%             'Env:PlotEpisodeFailed', ...
%             'No se pudo ejecutar plot_episode en episodio %d: %s', ...
%             this.episodeCounter, ...
%             ME.message);
%     end
% 
%     try
%         plot_episode2(this);
%     catch ME
%         warning( ...
%             'Env:PlotEpisode2Failed', ...
%             'No se pudo ejecutar plot_episode2 en episodio %d: %s', ...
%             this.episodeCounter, ...
%             ME.message);
%     end
% end
% 
% %% ============================================================
% %  INICIO NORMAL DEL RESET
% %% ============================================================
% 
% this.episodeTimestamp(1) = this.episodeTic.toc(this.c);
% this.episodeCounter = this.episodeCounter + 1;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % Reiniciar la causa de terminacion del nuevo episodio
% this.terminationReason = "";
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% %% Logs generales del episodio
% this.encoderLog = cell(this.maxNumberStepsInEpisodes, 1);
% this.encoderAdjustedLog = cell(this.maxNumberStepsInEpisodes, 1);
% this.actionLog = nan(this.maxNumberStepsInEpisodes, 4);
% this.actionSatLog = nan(this.maxNumberStepsInEpisodes, 4);
% this.rewardLog = nan(this.maxNumberStepsInEpisodes, 1);
% 
% %% Reward component logs
% this.rewardProgressLog  = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardAgreementLog = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardWrongDirLog  = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardNearLog      = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardSuccessLog   = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardEffortLog    = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardOscLog       = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardDeadZoneLog  = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardRawLog       = nan(this.maxNumberStepsInEpisodes, 1);
% this.rewardClippedLog   = nan(this.maxNumberStepsInEpisodes, 1);
% this.isClippedLog       = false(this.maxNumberStepsInEpisodes, 1);
% 
% %% Per-step metric logs
% this.meanDistLog = nan(this.maxNumberStepsInEpisodes, 1);
% this.mseLog      = nan(this.maxNumberStepsInEpisodes, 1);
% this.successLog  = nan(this.maxNumberStepsInEpisodes, 1);
% 
% %% Otros logs
% this.rewardIndividualLog = cell(this.maxNumberStepsInEpisodes, 4);
% this.emgLog = cell(this.maxNumberStepsInEpisodes, 1);
% this.flexConvertedLog = cell(this.maxNumberStepsInEpisodes, 1);
% 
% %% Sensitivity logs
% this.qLog          = nan(this.maxNumberStepsInEpisodes, 4);
% this.qRefLog       = nan(this.maxNumberStepsInEpisodes, 4);
% this.dqLog         = nan(this.maxNumberStepsInEpisodes, 4);
% this.aRawLog       = nan(this.maxNumberStepsInEpisodes, 4);
% this.aAppliedLog   = nan(this.maxNumberStepsInEpisodes, 4);
% this.dirAgreeLog   = nan(this.maxNumberStepsInEpisodes, 4);
% this.effectNormLog = nan(this.maxNumberStepsInEpisodes, 1);
% this.errNormLog    = nan(this.maxNumberStepsInEpisodes, 1);
% 
% %% Encoder diagnostic logs
% this.dErrLog          = nan(this.maxNumberStepsInEpisodes, 1);
% this.encRawLog        = nan(this.maxNumberStepsInEpisodes, 4);
% this.encEffectNormLog = nan(this.maxNumberStepsInEpisodes, 1);
% 
% %% Offset y estados iniciales del episodio
% this.qRefOffset = zeros(1,4);
% this.q0Episode = zeros(1,4);
% this.qRef0Episode = zeros(1,4);
% 
% %% Reiniciar memorias del estado
% this.prevQ = [];
% this.prevQrefPred = [];
% this.stateHist = [];
% 
% % State60: en S0 no existe una accion anterior
% this.prevAction = zeros(4,1);
% 
% %% Return home
% if this.returnHomeAtEndEpisode
%     drawnow
% 
%     if this.episodeType == EpisodeType.Closing
%         this.log("Reseting: going home");
% 
%         drawnow
%         completed = this.prosthesis.goHomePosition();
%         drawnow
% 
%         assert(completed, ...
%             "ERROR in reseting env. Prosthesis could not go home position");
% 
%         this.log("Reseted: at home");
%     end
% end
% 
% %% ============================================================
% %  CARGA DE DATOS PREGRABADOS
% %% ============================================================
% 
% if this.usePrerecorded
% 
%     if this.episodeType == EpisodeType.Closing
%         this.episodeType = EpisodeType.Opening;
%         side = 2;
% 
%         this.prosthesis.closeHand();
%     else
%         this.episodeType = EpisodeType.Closing;
% 
%         % Se genera un nuevo orden aleatorio al completar un ciclo
%         % de apertura/cierre sobre todas las repeticiones.
%         if mod(this.episodeCounter, 2*this.sizeDataset) == 1
%             this.episodes_shuffled = randperm(this.sizeDataset);
%         end
% 
%         side = 1;
%     end
% 
%     i = mod(this.episodeCounter, 2*this.sizeDataset);
% 
%     if i == 0
%         j = this.sizeDataset;
%     else
%         j = floor((i + 1)/2);
%     end
% 
%     this.repetitionId = this.episodes_shuffled(j);
% 
%     emg = this.emgSet{this.repetitionId, side};
%     g   = this.gloveSet{this.repetitionId, side};
% 
%     this.myo = RecordedMyo(emg);
%     this.glove = RecordedGlove(g);
%     this.emgLength = size(emg,1);
%     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     %inicializacion del guante
%     this.gloveLength = size(g,1);
%     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
%     this.log(sprintf( ...
%         '\n------------New Episode: %04d-------', ...
%         this.episodeCounter));
% 
%     this.log(sprintf( ...
%     'using rep: %d, hand %s, emg sz: %d, g. sz: %d', ...
%     this.repetitionId, ...
%     char(string(this.episodeType)), ...
%     this.emgLength, ...
%     this.gloveLength));
% end
% 
% drawnow
% 
% %% Reset timing
% if this.wait_in_step
%     this.period_realTic = tic;
%     this.episode_realTic = tic;
% end
% 
% %% ============================================================
% %  REINICIO ROBUSTO DE BUFFERS Y LECTURA INICIAL
% %% ============================================================
% 
% MAX_TRIES = 10;
% gotData = false;
% 
% for attempt = 1:MAX_TRIES
% 
%     this.glove.resetBuffer();
%     this.myo.resetBuffer();
%     this.prosthesis.resetBuffer();
% 
%     drawnow
%     this.periodTic.tic();
% 
%     if this.episodeType == EpisodeType.Opening
%         this.prosthesis.closeHand();
%         this.episodeTic.toc(10000);
%         this.prosthesis.read();
%         this.prosthesis.stop();
%     else
%         this.prosthesis.resetBuffer();
%     end
% 
%     drawnow
%     this.log("Reseting: waiting for buffer data");
% 
%     if this.usePrerecorded
%         % En modo pregrabado no se espera tiempo real.
%         emg = this.myo.readEmg(this.period);
%         flexData = this.glove.read(this.period);
%     else
%         if this.wait_in_step
%             this.period_realTic = tic;
% 
%             while toc(this.period_realTic) < this.period
%                 drawnow
%             end
%         else
%             while this.periodTic.toc() < this.period
%                 drawnow
%             end
%         end
% 
%         emg = this.myo.readEmg();
%         flexData = this.glove.read();
%     end
% 
%     this.log("Reseting: reading hardware");
%     motorData = this.prosthesis.read();
% 
%     if ~isempty(flexData) && ~isempty(emg)
%         gotData = true;
%         break
%     else
%         warning( ...
%             'Env:ResetMissingData', ...
%             'Reset: No flex o EMG data (intento %d/%d).', ...
%             attempt, ...
%             MAX_TRIES);
% 
%         pause(0.05);
%     end
% end
% 
% if ~gotData
%     error( ...
%         'Env:ResetTimeout', ...
%         ['RESET TIMEOUT: No llego EMG/flex despues de %d intentos. ' ...
%          'Revisa RecordedMyo, RecordedGlove y el valor de period.'], ...
%         MAX_TRIES);
% end
% 
% %% Store initial data
% this.emg = emg;
% this.motorData = motorData;
% this.flexData = flexData;
% 
% disp("motor data start")
% disp(motorData);
% disp("motor data end")
% 
% this.log(sprintf( ...
%     'encoder\t[%d %d %d %d]', ...
%     motorData(end,1), ...
%     motorData(end,2), ...
%     motorData(end,3), ...
%     motorData(end,4)));
% 
% this.log(sprintf( ...
%     'EmgSize %d. motorSize %d. glove size %d', ...
%     size(emg, 1), ...
%     size(motorData, 1), ...
%     size(flexData, 1)));
% 
% drawnow
% 
% %% ============================================================
% %  CALCULO DEL ESTADO INICIAL
% %% ============================================================
% 
% this.log('Reseted: Calculated initial state');
% this.log('Starts episode________');
% 
% assert(~isempty(emg), "EMG empty in reset");
% 
% this.State = this.calculateState(emg, motorData);
% InitialObservation = this.State;
% 
% %% Start new episode timing
% drawnow
% 
% this.episodeTimestamp(2) = this.episodeTic.toc();
% this.periodTic.tic();
% this.episodeTic.tic();
% 
% if this.wait_in_step
%     this.period_realTic = tic;
%     this.episode_realTic = tic;
% end
% 
% % %% ============================================================
% % %  FORMATO DE LOGS ESPERADO POR step.m
% % %% ============================================================
% % 
% % this.meanDistLog = NaN(1, this.maxNumberStepsInEpisodes);
% % this.mseLog      = NaN(1, this.maxNumberStepsInEpisodes);
% % this.successLog  = NaN(1, this.maxNumberStepsInEpisodes);
% % this.dErrLog     = NaN(1, this.maxNumberStepsInEpisodes);
% 
% %% Synchronize timing counters
% this.episodeTic.tic();
% this.periodTic.tic();
% this.prosthesis.resetBuffer();
% 
% %% Reiniciar contador y bandera de finalizacion
% this.c = 0;
% this.isDone = false;
% 
% end
% 
% 
% 
% 
% 
% % function InitialObservation = reset(this)
% % 
% % %% ============================================================
% % %  GUARDAR PLOTS DEL EPISODIO ANTERIOR SOLO EN EVALUACION
% % %  IMPORTANTE:
% % %  - Esto debe ir ANTES de limpiar logs.
% % %  - En training NO guarda plots.
% % %  - En evaluation guarda:
% % %       plot_episode  -> prediccion/glove/motores
% % %       plot_episode2 -> MYO/glove/motores
% % %% ============================================================
% % 
% % try
% %     cfg = configurables();
% %     runTraining = cfg.run_training;
% % catch
% %     runTraining = true;
% % end
% % 
% % if ~runTraining && this.episodeCounter > 0
% %     try
% %         plot_episode(this);
% %     catch ME
% %         warning("No se pudo ejecutar plot_episode en episodio %d: %s", ...
% %             this.episodeCounter, ME.message);
% %     end
% % 
% %     try
% %         plot_episode2(this);
% %     catch ME
% %         warning("No se pudo ejecutar plot_episode2 en episodio %d: %s", ...
% %             this.episodeCounter, ME.message);
% %     end
% % end
% % 
% % 
% % %% ============================================================
% % %  INICIO NORMAL DE RESET
% % %% ============================================================
% % 
% % this.episodeTimestamp(1) = this.episodeTic.toc(this.c);
% % this.episodeCounter = this.episodeCounter + 1;
% % 
% % this.encoderLog = cell(this.maxNumberStepsInEpisodes, 1);
% % this.encoderAdjustedLog = cell(this.maxNumberStepsInEpisodes, 1);
% % this.actionLog = nan(this.maxNumberStepsInEpisodes, 4);
% % this.actionSatLog = nan(this.maxNumberStepsInEpisodes, 4);
% % this.rewardLog = nan(this.maxNumberStepsInEpisodes, 1);
% % 
% % %% Reward component logs
% % this.rewardProgressLog  = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardAgreementLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardWrongDirLog  = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardNearLog      = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardSuccessLog   = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardEffortLog    = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardOscLog       = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardDeadZoneLog  = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardRawLog       = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardClippedLog   = nan(this.maxNumberStepsInEpisodes, 1);
% % this.isClippedLog       = false(this.maxNumberStepsInEpisodes, 1);
% % 
% % %% Per-step metric logs
% % this.meanDistLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.mseLog      = nan(this.maxNumberStepsInEpisodes, 1);
% % this.successLog  = nan(this.maxNumberStepsInEpisodes, 1);
% % 
% % this.rewardIndividualLog = cell(this.maxNumberStepsInEpisodes, 4);
% % this.emgLog = cell(this.maxNumberStepsInEpisodes, 1);
% % this.flexConvertedLog = cell(this.maxNumberStepsInEpisodes, 1);
% % 
% % %% Sensitivity logs
% % this.qLog          = nan(this.maxNumberStepsInEpisodes, 4);
% % this.qRefLog       = nan(this.maxNumberStepsInEpisodes, 4);
% % this.dqLog         = nan(this.maxNumberStepsInEpisodes, 4);
% % this.aRawLog       = nan(this.maxNumberStepsInEpisodes, 4);
% % this.aAppliedLog   = nan(this.maxNumberStepsInEpisodes, 4);
% % this.dirAgreeLog   = nan(this.maxNumberStepsInEpisodes, 4);
% % this.effectNormLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.errNormLog    = nan(this.maxNumberStepsInEpisodes, 1);
% % 
% % %% Encoder diagnostic logs
% % this.dErrLog          = nan(this.maxNumberStepsInEpisodes, 1);
% % this.encRawLog        = nan(this.maxNumberStepsInEpisodes, 4);
% % this.encEffectNormLog = nan(this.maxNumberStepsInEpisodes, 1);
% % 
% % %% Offset
% % this.qRefOffset = zeros(1,4);
% % this.q0Episode = zeros(1,4);
% % this.qRef0Episode = zeros(1,4);
% % 
% % %% Reiniciar memorias del estado
% % this.prevQ = [];
% % this.prevQrefPred = [];
% % this.stateHist = [];
% % 
% % % Para State60: acción anterior
% % if isprop(this, "prevAction")
% %     this.prevAction = zeros(1,4);
% % end
% % 
% % %% Return home
% % if this.returnHomeAtEndEpisode
% %     drawnow
% %     if this.episodeType == EpisodeType.Closing
% %         this.log("Reseting: going home");
% % 
% %         drawnow
% %         completed = this.prosthesis.goHomePosition();
% %         drawnow
% % 
% %         assert(completed, ...
% %             'ERROR in reseting env. Prostheshis could not go home position')
% % 
% %         this.log("Reseted: at home");
% %     end
% % end
% % 
% % %% Loading prerecorded
% % if this.usePrerecorded
% % 
% %     if this.episodeType == EpisodeType.Closing
% %         this.episodeType = EpisodeType.Opening;
% %         side = 2;
% % 
% %         this.prosthesis.closeHand();
% %     else
% %         this.episodeType = EpisodeType.Closing;
% % 
% %         if mod(this.episodeCounter, 2*this.sizeDataset) == 1
% %             this.episodes_shuffled = randperm(this.sizeDataset);
% %         end
% % 
% %         side = 1;
% %     end
% % 
% %     i = mod(this.episodeCounter, 2*this.sizeDataset);
% % 
% %     if i == 0
% %         j = this.sizeDataset;
% %     else
% %         j = floor((i + 1)/2);
% %     end
% % 
% %     this.repetitionId = this.episodes_shuffled(j);
% % 
% %     emg = this.emgSet{this.repetitionId, side};
% %     g   = this.gloveSet{this.repetitionId, side};
% % 
% %     this.myo = RecordedMyo(emg);
% %     this.glove = RecordedGlove(g);
% %     this.emgLength = size(emg,1);
% % 
% %     this.log(sprintf("\n------------New Episode: %04d-------", ...
% %         this.episodeCounter));
% % 
% %     this.log(sprintf("using rep: %d, hand %s, emg sz: %d, g. sz: %d", ...
% %         this.repetitionId, this.episodeType, size(emg, 1), size(g, 1)));
% % end
% % 
% % drawnow
% % 
% % %% Reset timing
% % if this.wait_in_step
% %     this.period_realTic = tic;
% %     this.episode_realTic = tic;
% % end
% % 
% % %% Robust buffer reset and initial data reading
% % MAX_TRIES = 10;
% % gotData = false;
% % 
% % for attempt = 1:MAX_TRIES
% % 
% %     this.glove.resetBuffer();
% %     this.myo.resetBuffer();
% %     this.prosthesis.resetBuffer();
% % 
% %     drawnow
% %     this.periodTic.tic();
% % 
% %     if this.episodeType == EpisodeType.Opening
% %         this.prosthesis.closeHand();
% %         this.episodeTic.toc(10000);
% %         this.prosthesis.read();
% %         this.prosthesis.stop();
% %     else
% %         this.prosthesis.resetBuffer();
% %     end
% % 
% %     drawnow
% %     this.log("Reseting: waiting for buffer data");
% % 
% %     if this.usePrerecorded
% %         emg = this.myo.readEmg(this.period);
% %         flexData = this.glove.read(this.period);
% %     else
% %         if this.wait_in_step
% %             this.period_realTic = tic;
% %             while toc(this.period_realTic) < this.period
% %                 drawnow
% %             end
% %         else
% %             while this.periodTic.toc() < this.period
% %                 drawnow
% %             end
% %         end
% % 
% %         emg = this.myo.readEmg();
% %         flexData = this.glove.read();
% %     end
% % 
% %     this.log("Reseting: reading hardware");
% %     motorData = this.prosthesis.read();
% % 
% %     if ~isempty(flexData) && ~isempty(emg)
% %         gotData = true;
% %         break
% %     else
% %         warning("Reset: No flex or EMG data (attempt %d/%d).", ...
% %             attempt, MAX_TRIES);
% %         pause(0.05);
% %     end
% % end
% % 
% % if ~gotData
% %     error("RESET TIMEOUT: No llegó EMG/flex después de %d intentos. Revisa RecordedMyo/RecordedGlove y period.", MAX_TRIES);
% % end
% % 
% % %% Store initial data
% % this.emg = emg;
% % this.motorData = motorData;
% % this.flexData = flexData;
% % 
% % disp("motor data start")
% % disp(motorData);
% % disp("motor data end")
% % 
% % this.log(sprintf('encoder\t[%d %d %d %d]', ...
% %     motorData(end,1), motorData(end,2), ...
% %     motorData(end,3), motorData(end,4)))
% % 
% % this.log(sprintf('EmgSize %d. motorSize %d. glove size %d', ...
% %     size(emg, 1), size(motorData, 1), size(flexData, 1)))
% % 
% % drawnow
% % 
% % %% Calculate initial state
% % this.log(sprintf(...
% %     "Reseted: Calculated initial state\nStarts episode________"));
% % 
% % assert(~isempty(emg), "EMG empty in reset")
% % 
% % this.State = this.calculateState(emg, motorData);
% % InitialObservation = this.State;
% % 
% % %% Start new episode timing
% % drawnow
% % this.episodeTimestamp(2) = this.episodeTic.toc();
% % this.periodTic.tic();
% % this.episodeTic.tic();
% % 
% % if this.wait_in_step
% %     this.period_realTic = tic;
% %     this.episode_realTic = tic;
% % end
% % 
% % %% Reinitialize logs as row vectors if your step.m expects this format
% % this.meanDistLog = NaN(1, this.maxNumberStepsInEpisodes);
% % this.mseLog      = NaN(1, this.maxNumberStepsInEpisodes);
% % this.successLog  = NaN(1, this.maxNumberStepsInEpisodes);
% % this.dErrLog     = NaN(1, this.maxNumberStepsInEpisodes);
% % 
% % %% Sync timing counters
% % this.episodeTic.tic();
% % this.periodTic.tic();
% % this.prosthesis.resetBuffer();
% % 
% % %% Step counter
% % this.c = 0;
% % this.isDone = false;
% % 
% % end
% % 
% % 
% 
% 
% 
% 
% 
% 
% 
% 
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% % function InitialObservation = reset(this)
% % %this.reset() method that resets environment to initial state and output
% % %initial observation. It uses the prosthesis built in method to go to home
% % %position.
% % %
% % %if false
% %     % if this.episodeCounter > 1
% %     % f = figure(2);
% %     % ax = gca;
% %     % drawnow
% %     % plot(ax, cat(1, this.emgLog{:}))
% %     % plot(ax, cat(1, this.flexConvertedLog{:}))
% %     % plot(ax, cat(1, this.encoderAdjustedLog{:}))
% %     % uiwait(f)
% % %end
% % %plot_episode(this)%for testing and save %DESCOMENTAR EN EVALUACION !!!!!!!!!!!! %COMENTAR EN TRAINING !!!!
% % %plot_episode2(this)%for training with MYO and glove %DESCOMENTAR EN EVALUACION !!!!!!!!!!!! %COMENTAR EN TRAINING !!!!
% % this.episodeTimestamp(1) = this.episodeTic.toc(this.c);
% % this.episodeCounter = this.episodeCounter + 1;
% % this.encoderLog = cell(this.maxNumberStepsInEpisodes, 1);
% % this.encoderAdjustedLog = cell(this.maxNumberStepsInEpisodes, 1);
% % this.actionLog = nan(this.maxNumberStepsInEpisodes, 4);
% % this.actionSatLog = nan(this.maxNumberStepsInEpisodes, 4);
% % this.rewardLog = nan(this.maxNumberStepsInEpisodes, 1);
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % this.rewardProgressLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardAgreementLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardWrongDirLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardNearLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardSuccessLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardEffortLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardOscLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardDeadZoneLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardRawLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.rewardClippedLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.isClippedLog = false(this.maxNumberStepsInEpisodes, 1);
% % 
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % % ---- Per-step metric logs (new)
% % this.meanDistLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.mseLog      = nan(this.maxNumberStepsInEpisodes, 1);
% % this.successLog  = nan(this.maxNumberStepsInEpisodes, 1);
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % this.rewardIndividualLog = cell(this.maxNumberStepsInEpisodes, 4);
% % this.emgLog = cell(this.maxNumberStepsInEpisodes, 1);
% % this.flexConvertedLog = cell(this.maxNumberStepsInEpisodes, 1);
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% %                        % LOGS DE SENSIBILIDAD %7
% %                        %logs limpios cada step%
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % this.qLog          = nan(this.maxNumberStepsInEpisodes, 4);
% % this.qRefLog       = nan(this.maxNumberStepsInEpisodes, 4);
% % this.dqLog         = nan(this.maxNumberStepsInEpisodes, 4);
% % this.aRawLog       = nan(this.maxNumberStepsInEpisodes, 4);
% % this.aAppliedLog   = nan(this.maxNumberStepsInEpisodes, 4);
% % this.dirAgreeLog   = nan(this.maxNumberStepsInEpisodes, 4);
% % this.effectNormLog = nan(this.maxNumberStepsInEpisodes, 1);
% % this.errNormLog    = nan(this.maxNumberStepsInEpisodes, 1);
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% %                        %logs para revisar encoders%
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % this.dErrLog          = nan(this.maxNumberStepsInEpisodes, 1);
% % this.encRawLog        = nan(this.maxNumberStepsInEpisodes, 4);
% % this.encEffectNormLog = nan(this.maxNumberStepsInEpisodes, 1);
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%----------------------%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % %%%%%%%%%%%%%%%%%%%%%%%% Offset %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % this.qRefOffset = zeros(1,4);
% % this.q0Episode = zeros(1,4);
% % this.qRef0Episode = zeros(1,4);
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % %%%%%%%%%%%%%%%%%%% Reiniciar memorias del estado %%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % Reiniciar memorias del estado
% % this.prevQ = [];
% % this.prevQrefPred = [];
% % % reiniciar historial
% % this.stateHist = [];
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % if this.returnHomeAtEndEpisode
% %     drawnow
% %     if this.episodeType == EpisodeType.Closing % check!
% %         %% # --------- Hardware
% %         % moves the prosthesis to the relax position
% %         this.log("Reseting: going home");
% % 
% %         drawnow
% %         completed = this.prosthesis.goHomePosition();
% %         drawnow
% %         assert(completed , ...
% %             'ERROR in reseting env. Prostheshis could not go home position')
% %         this.log("Reseted: at home");
% %     end
% % end
% % 
% % %% loading prerecorded
% % if this.usePrerecorded
% % 
% %     if this.episodeType == EpisodeType.Closing
% %         % closed->training gesture open
% %         this.episodeType = EpisodeType.Opening;
% %         side = 2;
% % 
% %         %--- calling closing function
% %         this.prosthesis.closeHand();
% %     else
% %         % hand open->training to gesture close
% %         this.episodeType = EpisodeType.Closing;
% % 
% %         % -- restarting resshufle
% %         if mod(this.episodeCounter, 2*this.sizeDataset) == 1
% %             this.episodes_shuffled = randperm(this.sizeDataset);
% %         end
% % 
% %         side = 1;
% %     end
% %     % --- finding idx
% %     i = mod(this.episodeCounter, 2*this.sizeDataset);
% %     if i == 0
% %         j = this.sizeDataset;
% %     else
% %         j = floor((i + 1)/2);
% %     end
% % 
% %     this.repetitionId = this.episodes_shuffled(j);
% % 
% %     % --- doing the loading
% %     emg = this.emgSet{this.repetitionId, side};
% %     g = this.gloveSet{this.repetitionId, side};
% %     this.myo = RecordedMyo(emg);
% %     this.glove = RecordedGlove(g);
% %     this.emgLength = size(emg,1);
% %     this.log(sprintf("\n------------New Episode: %04d-------", ...
% %         this.episodeCounter));
% %     this.log(sprintf("using rep: %d, hand %s, emg sz: %d, g. sz: %d", ...
% %         this.repetitionId, this.episodeType, size(emg, 1), size(g, 1)));
% % end
% % 
% % drawnow
% % %% reseting buffer and waiting initial data
% % if this.wait_in_step
% %     this.period_realTic = tic;
% %     this.episode_realTic = tic;
% % end
% % 
% % 
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%% reseting buffer and getting initial data (robust)        %%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% %     % --- reseting buffer and getting initial data (robust)
% %     if this.wait_in_step
% %         this.period_realTic = tic;
% %         this.episode_realTic = tic;
% %     end
% % 
% %     MAX_TRIES = 10;
% %     gotData = false;
% % 
% %     for attempt = 1:MAX_TRIES
% %         this.glove.resetBuffer();
% %         this.myo.resetBuffer();
% %         this.prosthesis.resetBuffer();
% %         drawnow
% %         this.periodTic.tic();
% % 
% %         %% close hand
% %         if this.episodeType == EpisodeType.Opening
% %             this.prosthesis.closeHand();
% %             this.episodeTic.toc(10000);
% %             this.prosthesis.read();
% %             this.prosthesis.stop();
% %         else
% %             this.prosthesis.resetBuffer();
% %         end
% %         drawnow
% %         this.log("Reseting: waiting for buffer data");
% % 
% %         % ---- IMPORTANT: no "waiting loops" in prerecorded/simulation mode
% %         if this.usePrerecorded
% %             % In prerecorded, we should NOT wait real time.
% %             % Just request a window; if empty, retry a few times then fail.
% %             emg = this.myo.readEmg(this.period);
% %             flexData = this.glove.read(this.period);
% %         else
% %             % Real/half-hardware timing behavior
% %             if this.wait_in_step
% %                 this.period_realTic = tic;
% %                 while toc(this.period_realTic) < this.period
% %                     drawnow
% %                 end
% %             else
% %                 while this.periodTic.toc() < this.period
% %                     drawnow
% %                 end
% %             end
% % 
% %             emg = this.myo.readEmg();      % E-by-8
% %             flexData = this.glove.read();  % n-by-9
% %         end
% % 
% %         this.log("Reseting: reading hardware");
% %         motorData = this.prosthesis.read(); % m-by-4
% % 
% %         if ~isempty(flexData) && ~isempty(emg)
% %             gotData = true;
% %             break
% %         else
% %             warning("Reset: No flex or EMG data (attempt %d/%d).", attempt, MAX_TRIES);
% %             pause(0.05);
% %         end
% %     end
% % 
% %     if ~gotData
% %         error("RESET TIMEOUT: No llegó EMG/flex después de %d intentos. Revisa RecordedMyo/RecordedGlove y period.", MAX_TRIES);
% %     end
% % 
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%% BUBLE WHILE ANTERIOR %%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % while true
% % %     this.glove.resetBuffer();
% % %     this.myo.resetBuffer();
% % %     this.prosthesis.resetBuffer();
% % %     drawnow
% % %     this.periodTic.tic();
% % % 
% % %     %% close hand
% % %     if this.episodeType == EpisodeType.Opening
% % %         this.prosthesis.closeHand();
% % %         this.episodeTic.toc(10000);
% % %         this.prosthesis.read();
% % %         this.prosthesis.stop();
% % %     else
% % %         this.prosthesis.resetBuffer();
% % %     end
% % %     drawnow
% % %     this.log("Reseting: waiting for buffer data");
% % % 
% % %     if this.wait_in_step
% % %         this.period_realTic = tic;
% % %         % waiting when half-hardware execution
% % %         while toc(this.period_realTic) < this.period
% % %             drawnow
% % %         end
% % %     end
% % % 
% % %     if this.usePrerecorded
% % %         % only in this case, it waits a period
% % %         emg = this.myo.readEmg(this.period);
% % %         flexData = this.glove.read(this.period);
% % %     else
% % %         while this.periodTic.toc() < this.period
% % %             drawnow
% % %         end
% % % 
% % %         emg = this.myo.readEmg(); % E-by-8
% % %         flexData = this.glove.read(); % n-by-9 double
% % %     end
% % % 
% % %     this.log("Reseting: reading hardware");
% % %     motorData = this.prosthesis.read(); % m-by-4 double
% % % 
% % %     if ~isempty(flexData) && ~isempty(emg)
% % %         break
% % %     else
% % %         warning('No flex or EMG data, waiting again')
% % %         pause(0.5); % Espera un poco antes de intentar nuevamente
% % %     end
% % % end
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % this.emg = emg;
% % this.motorData = motorData;
% % disp("motor data start")
% % disp(motorData);
% % disp("motor data end")
% % this.flexData = flexData;
% % 
% % this.log(sprintf('encoder\t[%d %d %d %d]',motorData(end,1),...
% %    motorData(end,2),motorData(end,3),motorData(end,4)))
% % this.log(sprintf('EmgSize %d. motorSize %d. glove size %d', ...
% %    size(emg, 1), size(motorData, 1), size(motorData, 1)))
% % drawnow
% % 
% % %% # --------- Update state
% % this.log(sprintf(...
% %     "Reseted: Calculated initial state\nStarts episode________"));
% % 
% % assert(~isempty(emg), "EMG empty in reset")
% % 
% % this.State = this.calculateState(emg, motorData);
% % InitialObservation = this.State;
% % 
% % % (optional) use notifyEnvUpdated to signal that the
% % % environment has been updated (e.g. to update visualization)
% % % notifyEnvUpdated(this);
% % 
% % %% ---- start new episode
% % drawnow
% % this.episodeTimestamp(2) = this.episodeTic.toc();
% % this.periodTic.tic();
% % this.episodeTic.tic();
% % 
% % % this.prosthesis.resetBuffer();
% % if this.wait_in_step % CHECK why tic twice??
% %     this.period_realTic = tic;
% %     this.episode_realTic = tic;
% % end
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % --- init logs por step para el nuevo episodio
% % this.meanDistLog = NaN(1, this.maxNumberStepsInEpisodes);
% % this.mseLog      = NaN(1, this.maxNumberStepsInEpisodes);
% % this.successLog  = NaN(1, this.maxNumberStepsInEpisodes);
% % 
% % % --- sensibilidad (si la usas)
% % this.dErrLog = NaN(1, this.maxNumberStepsInEpisodes);
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % --- Sync sim timing counters at episode start (avoid timing going backwards)
% % this.episodeTic.tic();
% % this.periodTic.tic();
% % this.prosthesis.resetBuffer();
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% % 
% % this.c = 0;
% % this.isDone = false;
% % end