function [observation, reward, isDone, loggedSignals] = step(this, action)
% step
%
% Generic transition function for the prosthesis RL environment.
%
% Responsibilities:
%   1) Validate and apply the selected action.
%   2) Read EMG, glove and motor data.
%   3) Update generic state memories.
%   4) Build the next observation through calculateState.m.
%   5) Compute reward and per-step metrics.
%   6) Detect episode termination.
%   7) Save episode diagnostics and consolidated tables.
%
% IMPORTANT:
% The composition of the state is not hard-coded here. It is delegated to
% calculateState.m and defineObservationInfo.m.

    %% 1. STEP COUNTER
    this.c = this.c + 1;
    t = this.c;

    if t > this.maxNumberStepsInEpisodes
        error( ...
            'Env:StepBufferOverflow', ...
            ['El step %d supera maxNumberStepsInEpisodes=%d. ' ...
             'Revisa checkEndEpisode.m o aumenta el limite.'], ...
            t, this.maxNumberStepsInEpisodes);
    end

    %% 2. ACTION VALIDATION
    if this.unifyActions
        action = action * [1 1 1 1];
    end

    if iscell(action)
        action = cell2mat(action);
    end

    if ~isnumeric(action)
        error('Env:NonNumericAction', ...
            'La accion debe ser numerica.');
    end

    action = double(action(:)');

    if numel(action) ~= 4
        error( ...
            'Env:InvalidActionSize', ...
            'La accion debe contener 4 componentes; se recibieron %d.', ...
            numel(action));
    end

    if this.forceActionDebug
        action = double(this.forcedActionValue(:)');
    end

    this.actionLog(t,:) = action;

    if this.verbose
        fprintf('  actions=[%2d %2d %2d %2d]\n', action);
    end

    %% 3. ACTION SATURATION AND CONTROLLER COMMAND
    actionSat = action;

    if this.rf_modify_actions
        actionSat = max(min(actionSat, 1), -1);
    end

    this.actionSatLog(t,:) = actionSat;

    actionGain = configurables('actionGain');
    actionApplied = actionSat .* this.speeds .* actionGain;
    actionApplied = max(min(actionApplied, 255), -255);

    %% 4. APPLY ACTION
    drawnow;

    completed = this.prosthesis.sendAllSpeed( ...
        actionApplied(1), actionApplied(2), ...
        actionApplied(3), actionApplied(4));

    assert(completed, ...
        'Env:ControllerCommandFailed', ...
        'Error al enviar las velocidades al controlador.');

    while this.periodTic.toc() < this.period
        drawnow;
    end

    if this.wait_in_step
        while toc(this.period_realTic) < this.period
            drawnow;
        end
    end

    %% 5. READ SENSORS
    if this.usePrerecorded
        tElapsed = this.periodTic.elapsed_time;

        assert( ...
            tElapsed > 0.9*this.period && ...
            tElapsed < 1.1*this.period, ...
            'Env:InvalidElapsedTime', ...
            ['El tiempo transcurrido %.4f s no coincide con ' ...
             'period=%.4f s.'], ...
            tElapsed, this.period);

        emg = this.myo.readEmg(tElapsed);
        flexData = this.glove.read(tElapsed);
    else
        emg = this.myo.readEmg();
        flexData = this.glove.read();
    end

    motorData = this.prosthesis.read();

    %% 6. ROBUST SENSOR FALLBACKS
    if isempty(motorData)
        warning( ...
            'Env:EmptyMotorStep', ...
            ['motorData vacio en episodio %d, step %d. ' ...
             'Se reutiliza la lectura anterior.'], ...
            this.episodeCounter, t);

        motorData = this.motorData;
    else
        this.motorData = motorData;
    end

    if isempty(motorData)
        error( ...
            'Env:NoMotorFallback', ...
            ['motorData esta vacio y no existe una lectura anterior ' ...
             'disponible.']);
    end

    this.encoderLog{t} = motorData;
    encRaw = motorData(end,:);

    if isempty(emg)
        warning( ...
            'Env:EmptyEMGStep', ...
            ['EMG vacio en episodio %d, step %d. ' ...
             'Se reutiliza la ventana anterior.'], ...
            this.episodeCounter, t);

        emg = this.emg;
    else
        this.emg = emg;
    end

    if isempty(emg)
        error( ...
            'Env:NoEMGFallback', ...
            ['EMG esta vacio y no existe una ventana anterior ' ...
             'disponible.']);
    end

    if isempty(flexData)
        warning( ...
            'Env:EmptyGloveStep', ...
            ['Glove vacio en episodio %d, step %d. ' ...
             'Se reutiliza la muestra anterior.'], ...
            this.episodeCounter, t);

        flexData = this.flexData;
    else
        this.flexData = flexData;
    end

    if isempty(flexData)
        error( ...
            'Env:NoGloveFallback', ...
            ['Glove esta vacio y no existe una muestra anterior ' ...
             'disponible.']);
    end

    this.periodTic.tic();

    if this.wait_in_step
        this.period_realTic = tic;
    end

    this.log(sprintf( ...
        ['%d. T=%.3f s. EMG rows=%d. encoder rows=%d. ' ...
         'glove rows=%d'], ...
        t, this.episodeTic.toc(t), ...
        size(emg,1), size(motorData,1), size(flexData,1)));

    %% 7. GENERIC STATE AUXILIARY VARIABLES
    encRawMat = this.motorData;
    encRawLast = encRawMat(end,:);

    encMin = [-10, 0, -1, 0];
    encMax = [175, 235, 485, 185];

    this.adjustEnc = ...
        (double(encRawMat) - encMin) ./ ...
        (encMax - encMin);

    this.adjustEnc = max(0, min(1, this.adjustEnc));

    if this.verbose && (t == 1 || mod(t,5) == 0)
        fprintf('\n[ENC DEBUG] step=%d\n', t);
        fprintf('encRaw(end,:)    = %s\n', mat2str(encRawLast,4));
        fprintf('adjustEnc(end,:) = %s\n', ...
            mat2str(this.adjustEnc(end,:),4));

        if ~isempty(this.flexConverted)
            fprintf('qRef anterior   = %s\n\n', ...
                mat2str(this.flexConverted(end,:),4));
        end
    end

    this.prevAction = actionSat(:);

    %% 8. BUILD NEXT OBSERVATION
    this.State = this.calculateState(emg, motorData);
    observation = this.State;

    expectedObsLength = prod(getObservationInfo(this).Dimension);

    assert( ...
        numel(observation) == expectedObsLength, ...
        'Env:ObservationLengthMismatch', ...
        ['calculateState devolvio %d valores y ObservationInfo ' ...
         'espera %d.'], ...
        numel(observation), expectedObsLength);

    if isempty(this.adjustEnc) || isempty(this.flexConverted)
        error( ...
            'Env:StateContract', ...
            ['calculateState debe actualizar adjustEnc y flexConverted ' ...
             'para que la reward y las metricas sean genericas.']);
    end

    %% 9. REWARD
    rewardInfo = struct();

    try
        [reward, rewardVector, rewardInfo] = ...
            this.reward_function(this, actionSat);
    catch firstError
        try
            [reward, rewardVector] = ...
                this.reward_function(this, actionSat);
            rewardInfo = struct();
        catch
            try
                [reward, rewardVector, rewardInfo] = ...
                    this.reward_function(this, actionSat, []);
            catch
                rethrow(firstError);
            end
        end
    end

    rProgress = getfield_or_default(rewardInfo, 'rProgress', NaN);
    rAgreement = getfield_or_default(rewardInfo, 'rAgreement', NaN);
    rWrongDirection = getfield_or_default(rewardInfo, 'rWrongDirection', NaN);
    rNear = getfield_or_default(rewardInfo, 'rNear', NaN);
    rSuccess = getfield_or_default(rewardInfo, 'rSuccess', NaN);
    rEffort = getfield_or_default(rewardInfo, 'rEffort', NaN);
    rOscillation = getfield_or_default(rewardInfo, 'rOscillation', NaN);
    rDeadZone = getfield_or_default(rewardInfo, 'rDeadZone', NaN);
    rewardRaw = getfield_or_default(rewardInfo, 'rewardRaw', reward);
    rewardClipped = getfield_or_default(rewardInfo, 'rewardClipped', reward);
    isClipped = getfield_or_default(rewardInfo, 'isClipped', false);

    %% 10. PER-STEP METRICS
    q = reshape(this.adjustEnc(end,:), 1, []);
    qRef = reshape(this.flexConverted(end,:), 1, []);

    if numel(q) ~= 4 || numel(qRef) ~= 4
        error( ...
            'Env:InvalidMetricVectors', ...
            'q y qRef deben contener exactamente 4 valores.');
    end

    e = q - qRef;

    this.qLog(t,:) = q;
    this.qRefLog(t,:) = qRef;

    this.aRawLog(t,:) = actionSat;
    this.aAppliedLog(t,:) = actionApplied;

    if t == 1
        dq = zeros(1,4);
    else
        dq = q - this.qLog(t-1,:);
    end

    this.dqLog(t,:) = dq;
    this.effectNormLog(t) = norm(dq);

    this.encRawLog(t,:) = encRaw;

    if t == 1
        dEncRaw = zeros(1,4);
    else
        dEncRaw = encRaw - this.encRawLog(t-1,:);
    end

    this.encEffectNormLog(t) = norm(dEncRaw);
    this.errNormLog(t) = norm(e);

    if t == 1
        this.dErrLog(t) = 0;
    else
        this.dErrLog(t) = ...
            this.errNormLog(t-1) - this.errNormLog(t);
    end

    observedDirection = sign(dq);
    desiredDirection = -sign(e);

    this.dirAgreeLog(t,:) = ...
        (observedDirection == desiredDirection) & ...
        (observedDirection ~= 0);

    this.meanDistStep = mean(abs(e));
    this.mseStep = mean(e.^2);

    thrSuccess = 0.20;
    thrNear = 0.30;

    absErr = abs(e);

    this.successStep = all(absErr < thrSuccess);
    this.nearSuccessStep = all(absErr < thrNear);

    %% 11. PER-STEP LOGS
    this.emgLog{t} = emg;
    this.encoderAdjustedLog{t} = this.adjustEnc;

    this.rewardLog(t) = reward;

    this.rewardProgressLog(t) = rProgress;
    this.rewardAgreementLog(t) = rAgreement;
    this.rewardWrongDirLog(t) = rWrongDirection;
    this.rewardNearLog(t) = rNear;
    this.rewardSuccessLog(t) = rSuccess;
    this.rewardEffortLog(t) = rEffort;
    this.rewardOscLog(t) = rOscillation;
    this.rewardDeadZoneLog(t) = rDeadZone;
    this.rewardRawLog(t) = rewardRaw;
    this.rewardClippedLog(t) = rewardClipped;
    this.isClippedLog(t) = isClipped;

    this.rewardIndividualLog{t} = rewardVector;
    this.flexConvertedLog{t} = this.flexConverted;

    this.meanDistLog(t) = this.meanDistStep;
    this.mseLog(t) = this.mseStep;
    this.successLog(t) = this.successStep;
    this.nearSuccessLog(t) = this.nearSuccessStep;

    %% 12. TERMINAL CONDITION
    isDone = this.checkEndEpisode();

    if isDone
        if strlength(string(this.terminationReason)) == 0
            warning( ...
                'Env:MissingTerminationReason', ...
                ['El episodio %d termino, pero terminationReason ' ...
                 'esta vacio. Se asignara Unknown.'], ...
                this.episodeCounter);

            this.terminationReason = "Unknown";
        end

        fprintf('\n[EPISODE TERMINATION]\n');
        fprintf('Episode:            %d\n', this.episodeCounter);
        fprintf('Steps:              %d\n', t);
        fprintf('Myo exhausted:      %d\n', this.myo.exhausted);
        fprintf('Glove exhausted:    %d\n', this.glove.exhausted);
        fprintf('Termination reason: %s\n', ...
            char(string(this.terminationReason)));

        this.episodeCount = this.episodeCount + 1;
        epIdx = this.episodeCount;

        this.episodeStepsHistory(epIdx,1) = t;
        this.terminationReasonHistory(epIdx,1) = ...
            string(this.terminationReason);
        this.repetitionIdHistory(epIdx,1) = this.repetitionId;
        this.episodeTypeHistory(epIdx,1) = string(this.episodeType);
        this.emgLengthHistory(epIdx,1) = this.emgLength;
        this.gloveLengthHistory(epIdx,1) = this.gloveLength;

        this.meanDistEpisode(epIdx) = ...
            mean(this.meanDistLog(1:t), 'omitnan');
        this.successRateEpisode(epIdx) = ...
            mean(this.successLog(1:t), 'omitnan');
        this.mseEpisode(epIdx) = ...
            mean(this.mseLog(1:t), 'omitnan');

        this.minErrNormEpisode(epIdx) = ...
            min(this.errNormLog(1:t), [], 'omitnan');
        this.finalErrNormEpisode(epIdx) = this.errNormLog(t);

        finalErr = abs(e);

        this.finalAbsErrEpisode = finalErr;
        this.finalMeanAbsErr = mean(finalErr);
        this.finalMaxAbsErr = max(finalErr);
        this.nearSuccessEpisode = ...
            any(this.nearSuccessLog(1:t) == 1);

        this.finalMeanAbsErrEpisode(epIdx) = ...
            this.finalMeanAbsErr;
        this.finalMaxAbsErrEpisode(epIdx) = ...
            this.finalMaxAbsErr;
        this.nearSuccessEpisodeHistory(epIdx) = ...
            this.nearSuccessEpisode;

        episodeActions = this.actionLog(1:t,:);
        [uniqueActions, ~, actionClass] = ...
            unique(episodeActions, 'rows');
        actionCounts = accumarray(actionClass, 1);

        fprintf('\n[EP DIAG] final abs error per motor = %s\n', ...
            mat2str(finalErr,4));
        fprintf( ...
            ['[EP DIAG] final mean(abs(err)) = %.6f | ' ...
             'final max(abs(err)) = %.6f\n'], ...
            this.finalMeanAbsErr, this.finalMaxAbsErr);
        fprintf( ...
            ['[EP DIAG] strict success ever = %d | ' ...
             'near success ever = %d\n'], ...
            any(this.successLog(1:t) == 1), ...
            this.nearSuccessEpisode);

        fprintf('[EP DIAG] unique actions used = %d\n', ...
            size(uniqueActions,1));

        for k = 1:size(uniqueActions,1)
            fprintf('  action %s -> %d times\n', ...
                mat2str(uniqueActions(k,:)), ...
                actionCounts(k));
        end

        encoderEpisode = this.encRawLog(1:t,:);
        encoderMinimum = min(encoderEpisode, [], 1);
        encoderMaximum = max(encoderEpisode, [], 1);

        fprintf('[ENC RANGE] min per motor = %s\n', ...
            mat2str(encoderMinimum,4));
        fprintf('[ENC RANGE] max per motor = %s\n', ...
            mat2str(encoderMaximum,4));

        if t > 1
            encoderDifference = diff(encoderEpisode, 1, 1);
            meanAbsEncoderDifference = ...
                mean(abs(encoderDifference), 1, 'omitnan');
        else
            meanAbsEncoderDifference = zeros(1,4);
        end

        fprintf('[ENC MOTOR DIAG] mean abs dEnc per motor = %s\n', ...
            mat2str(meanAbsEncoderDifference,4));

        fprintf( ...
            ['\n[ENC RAW] mean ||dEnc|| = %.6f | ' ...
             'dead-zone raw = %.2f%%\n'], ...
            mean(this.encEffectNormLog(1:t), 'omitnan'), ...
            100 * mean(this.encEffectNormLog(1:t) < 1e-9, 'omitnan'));

        %% 13. SAVE ENCODER DIAGNOSTIC
        outDir = fullfile(this.episode_folder, 'encoder_diagnostics');

        if ~isfolder(outDir)
            mkdir(outDir);
        end

        % Defensive orientation check for scalar logs.
        scalarLogNames = { ...
            'rewardLog', ...
            'rewardProgressLog', ...
            'rewardAgreementLog', ...
            'rewardWrongDirLog', ...
            'rewardNearLog', ...
            'rewardSuccessLog', ...
            'rewardEffortLog', ...
            'rewardOscLog', ...
            'rewardDeadZoneLog', ...
            'rewardRawLog', ...
            'rewardClippedLog', ...
            'isClippedLog', ...
            'effectNormLog', ...
            'encEffectNormLog', ...
            'errNormLog', ...
            'dErrLog', ...
            'meanDistLog', ...
            'mseLog', ...
            'successLog', ...
            'nearSuccessLog'};

        for logIndex = 1:numel(scalarLogNames)
            currentLogName = scalarLogNames{logIndex};
            currentLog = this.(currentLogName);

            if numel(currentLog) < t
                error( ...
                    'Env:IncompleteScalarLog', ...
                    ['El log %s contiene %d valores y el episodio ' ...
                     'requiere al menos %d.'], ...
                    currentLogName, ...
                    numel(currentLog), ...
                    t);
            end
        end

        encoderDiag = struct();

        encoderDiag.episodeCount = epIdx;
        encoderDiag.episodeCounter = this.episodeCounter;
        encoderDiag.repetitionId = this.repetitionId;
        encoderDiag.episodeType = this.episodeType;
        encoderDiag.steps = t;

        encoderDiag.emgLength = this.emgLength;
        encoderDiag.gloveLength = this.gloveLength;
        encoderDiag.myoExhausted = this.myo.exhausted;
        encoderDiag.gloveExhausted = this.glove.exhausted;
        encoderDiag.terminationReason = ...
            string(this.terminationReason);

        encoderDiag.encRawLog = this.encRawLog(1:t,:);
        encoderDiag.adjustEncLog = this.qLog(1:t,:);
        encoderDiag.flexConvertedLog = this.qRefLog(1:t,:);

        encoderDiag.dqLog = this.dqLog(1:t,:);
        encoderDiag.encEffectNormLog = ...
            reshape(this.encEffectNormLog(1:t), [], 1);

        encoderDiag.effectNormLog = ...
            reshape(this.effectNormLog(1:t), [], 1);

        encoderDiag.errNormLog = ...
            reshape(this.errNormLog(1:t), [], 1);

        encoderDiag.dErrLog = ...
            reshape(this.dErrLog(1:t), [], 1);

        encoderDiag.rewardLog = ...
            reshape(this.rewardLog(1:t), [], 1);

        encoderDiag.rewardProgressLog = ...
            reshape(this.rewardProgressLog(1:t), [], 1);

        encoderDiag.rewardAgreementLog = ...
            reshape(this.rewardAgreementLog(1:t), [], 1);

        encoderDiag.rewardWrongDirLog = ...
            reshape(this.rewardWrongDirLog(1:t), [], 1);

        encoderDiag.rewardNearLog = ...
            reshape(this.rewardNearLog(1:t), [], 1);

        encoderDiag.rewardSuccessLog = ...
            reshape(this.rewardSuccessLog(1:t), [], 1);

        encoderDiag.rewardEffortLog = ...
            reshape(this.rewardEffortLog(1:t), [], 1);

        encoderDiag.rewardOscLog = ...
            reshape(this.rewardOscLog(1:t), [], 1);

        encoderDiag.rewardDeadZoneLog = ...
            reshape(this.rewardDeadZoneLog(1:t), [], 1);

        encoderDiag.rewardRawLog = ...
            reshape(this.rewardRawLog(1:t), [], 1);

        encoderDiag.rewardClippedLog = ...
            reshape(this.rewardClippedLog(1:t), [], 1);

        encoderDiag.isClippedLog = ...
            reshape(this.isClippedLog(1:t), [], 1);

        encoderDiag.actionLog = this.actionLog(1:t,:);
        encoderDiag.aRawLog = this.aRawLog(1:t,:);
        encoderDiag.aAppliedLog = this.aAppliedLog(1:t,:);
        encoderDiag.actionSatLog = this.actionSatLog(1:t,:);

        encoderDiag.meanDistLog = ...
            reshape(this.meanDistLog(1:t), [], 1);

        encoderDiag.mseLog = ...
            reshape(this.mseLog(1:t), [], 1);

        encoderDiag.successLog = ...
            reshape(this.successLog(1:t), [], 1);

        encoderDiag.nearSuccessLog = ...
            reshape(this.nearSuccessLog(1:t), [], 1);

        diagFile = fullfile( ...
            outDir, ...
            sprintf('encoder_diag_ep_%04d.mat', epIdx));

        save(diagFile, 'encoderDiag');

        fprintf('\n[ENC DIAG SAVED] %s\n', diagFile);

        %% 14. SAVE CONSOLIDATED TRAINING TABLES
        try
            this.saveTrainingDiagnosticTables();
        catch ME
            warning( ...
                'Env:TrainingDiagnosticTablesFailed', ...
                ['No se pudieron guardar las tablas diagnosticas ' ...
                 'del episodio %d: %s'], ...
                epIdx, ME.message);
        end
    end

    %% 15. STANDARD EPISODE SAVE
    if isDone && this.flagSaveTraining
        this.saveEpisode();
    end

    notifyEnvUpdated(this);
    loggedSignals = [];
    drawnow;
end

function value = getfield_or_default(S, fieldName, defaultValue)
    if isstruct(S) && isfield(S, fieldName)
        value = S.(fieldName);
    else
        value = defaultValue;
    end
end

