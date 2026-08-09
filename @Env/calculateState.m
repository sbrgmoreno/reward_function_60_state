
%%%%%%%%%%%%%%%%%%%%% state 60
%%%%%%%%%%%%%%%%%%%%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function state = calculateState(this, emg, motorData)
% calculateState
%
% Construye State60:
%
%   40 EMG features
%   4 q
%   4 q_ref_pred
%   4 err
%   4 dq
%   4 a_prev
%
% Total:
%   40 + 4 + 4 + 4 + 4 + 4 = 60
%
% IMPORTANTE:
%   q_ref_pred se obtiene del predictor EMG.
%   No requiere qref_calibration.mat.
%
% Orden final:
%
%   state = [
%       emgFeatures;
%       q;
%       qRefPred;
%       err;
%       dq;
%       aPrev
%   ];

    %% ============================================================
    % 1. Configuración
    % =============================================================

    numEMGFeatures = configurables("numEMGFeatures");
    configuredStateLength = configurables("stateLength");

    numMotors = 4;
    expectedStateLength = numEMGFeatures + 5*numMotors;

    assert(numEMGFeatures == 40, ...
        ['State60 espera 40 características EMG, ' ...
         'pero se configuraron %d.'], ...
        numEMGFeatures);

    assert(configuredStateLength == 60, ...
        ['configurables("stateLength") debe ser 60, ' ...
         'pero actualmente es %d.'], ...
        configuredStateLength);

    assert(expectedStateLength == 60, ...
        'La longitud calculada del estado no es 60.');

    %% ============================================================
    % 2. Validar entradas
    % =============================================================

    if isempty(emg)
        error("calculateState:EmptyEMG", ...
            "La ventana EMG recibida está vacía.");
    end

    if isempty(motorData)
        error("calculateState:EmptyMotorData", ...
            "motorData está vacío.");
    end

    if size(motorData,2) ~= numMotors
        error("calculateState:InvalidMotorData", ...
            ['motorData debe tener cuatro columnas. ' ...
             'Tamaño recibido: %s.'], ...
            mat2str(size(motorData)));
    end

    %% ============================================================
    % 3. Características EMG
    % =============================================================

    emgFeatures = this.featureCalculator(emg);
    emgFeatures = double(emgFeatures(:));

    assert(numel(emgFeatures) == numEMGFeatures, ...
        ['Se esperaban %d características EMG, ' ...
         'pero se obtuvieron %d.'], ...
        numEMGFeatures, ...
        numel(emgFeatures));

    if any(~isfinite(emgFeatures))
        error("calculateState:InvalidEMGFeatures", ...
            "Las características EMG contienen NaN o Inf.");
    end

    %% ============================================================
    % 4. Posición normalizada q
    % =============================================================

    % Límites utilizados en el entorno para normalizar los encoders.
    encMin = [-10, 0, -1, 0];
    encMax = [175, 235, 485, 185];

    adjustedEncoder = ...
        (double(motorData) - encMin) ./ ...
        (encMax - encMin);

    adjustedEncoder = max(0, min(1, adjustedEncoder));

    % Guardar para reward, métricas y diagnósticos.
    this.adjustEnc = adjustedEncoder;

    q = adjustedEncoder(end,:);
    q = reshape(q,1,numMotors);

    %% ============================================================
    % 5. Referencia predicha desde EMG
    % =============================================================

    % El predictor histórico recibe las 40 características EMG.
    %
    % Algunas implementaciones esperan 1x40 y otras aceptan 40x1.
    % Se utiliza una fila para conservar el formato habitual.

    qRefPred = predictQrefFromEMG(emgFeatures');
    qRefPred = double(qRefPred(:)');

    if numel(qRefPred) ~= numMotors
        error("calculateState:InvalidQrefPrediction", ...
            ['predictQrefFromEMG debe devolver cuatro valores, ' ...
             'pero devolvió %d.'], ...
            numel(qRefPred));
    end

    if any(~isfinite(qRefPred))
        error("calculateState:NonFiniteQrefPrediction", ...
            "q_ref_pred contiene NaN o Inf.");
    end

    qRefPred = max(0, min(1, qRefPred));

    % flexConverted es la referencia usada posteriormente por la reward
    % y por los logs del entorno.
    this.flexConverted = qRefPred;

    %% ============================================================
    % 6. Error
    % =============================================================

    % Convención empleada por las recompensas históricas:
    %
    %   e = q - q_ref
    %
    % Esta convención coincide con:
    %
    %   q     = this.adjustEnc(end,:);
    %   q_ref = this.flexConverted(end,:);
    %   e     = q - q_ref;

    err = q - qRefPred;
    err = max(-1, min(1, err));

    %% ============================================================
    % 7. Cambio de posición dq
    % =============================================================

    if isempty(this.prevQ)
        dq = zeros(1,numMotors);
    else
        previousQ = reshape(double(this.prevQ),1,numMotors);
        dq = q - previousQ;
    end

    dq = max(-1, min(1, dq));

    % q actual será q anterior en la próxima llamada.
    this.prevQ = q;

    %% ============================================================
    % 8. Acción anterior
    % =============================================================

    if isempty(this.prevAction)
        aPrev = zeros(1,numMotors);
    else
        aPrev = reshape(double(this.prevAction),1,[]);

        if numel(aPrev) ~= numMotors
            error("calculateState:InvalidPreviousAction", ...
                ['prevAction debe contener cuatro componentes, ' ...
                 'pero contiene %d.'], ...
                numel(aPrev));
        end
    end

    aPrev = max(-1, min(1,aPrev));

    %% ============================================================
    % 9. Construcción de State60
    % =============================================================

    state = [ ...
        emgFeatures; ...
        q(:); ...
        qRefPred(:); ...
        err(:); ...
        dq(:); ...
        aPrev(:)];

    state = double(state(:));

    %% ============================================================
    % 10. Validaciones finales
    % =============================================================

    if numel(state) ~= expectedStateLength
        error("calculateState:InvalidStateLength", ...
            ['State60 debe contener %d elementos, ' ...
             'pero contiene %d.'], ...
            expectedStateLength, ...
            numel(state));
    end

    if any(~isfinite(state))
        error("calculateState:NonFiniteState", ...
            "State60 contiene NaN o Inf.");
    end

    assert(all(q >= 0 & q <= 1), ...
        "q contiene valores fuera de [0,1].");

    assert(all(qRefPred >= 0 & qRefPred <= 1), ...
        "q_ref_pred contiene valores fuera de [0,1].");

    assert(all(err >= -1 & err <= 1), ...
        "err contiene valores fuera de [-1,1].");

    assert(all(dq >= -1 & dq <= 1), ...
        "dq contiene valores fuera de [-1,1].");

    assert(all(aPrev >= -1 & aPrev <= 1), ...
        "a_prev contiene valores fuera de [-1,1].");


    fprintf( ...
    '[STATE60] length=%d | q=%s | qRef=%s | dq=%s | aPrev=%s\n', ...
    numel(state), ...
    mat2str(q,3), ...
    mat2str(qRefPred,3), ...
    mat2str(dq,3), ...
    mat2str(aPrev,3));

end



%%%%%%%%%%%%%%%%%%%%% state 56 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%function state = calculateState(this, emg, motorData)
% % calculateState returns the normalized state:
% % [EMG features; q; q_ref_pred; err_pred = q_ref_pred - q; dq]
% %
% % Dimensión:
% % 40 EMG + 4 q + 4 q_ref_pred + 4 err_pred + 4 dq = 56
% 
%     %% =========================================================
%     % 1) EMG features
%     % =========================================================
%     emg = this.featureCalculator(emg);   % expected 40x1
%     emg = emg(:);
% 
%     %% =========================================================
%     % 2) q actual
%     % =========================================================
%     if ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';   % 4x1
%     else
%         encRawMat = motorData;
% 
%         encMin = [-10, 0, -1, 0];
%         encMax = [175, 235, 485, 185];
% 
%         qMat = (encRawMat - encMin) ./ (encMax - encMin);
%         qMat = max(0, min(1, qMat));
%         q = qMat(end,:)';
%     end
% 
%     q = max(0, min(1, q));
% 
%     %% =========================================================
%     % 3) q_ref_pred desde predictor supervisado EMG -> q_ref
%     % =========================================================
%     % q_ref_pred = predictQrefFromEMG(emg);   % 4x1
%     % q_ref_pred = q_ref_pred(:);
%     % q_ref_pred = max(0, min(1, q_ref_pred)); %normalizo
% 
%     %%%%%%%%%%%%%% suavizacion de las senales de la intencion (prediccion
%     %%%%%%%%%%%%%% de EMG 8 canales [] %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     q_ref_pred_raw = predictQrefFromEMG(emg);
%     q_ref_pred_raw = q_ref_pred_raw(:);
%     q_ref_pred_raw = max(0, min(1, q_ref_pred_raw));
% 
%     alphaQref = 0.15;
% 
%     if isempty(this.prevQrefPred)
%         q_ref_pred = q_ref_pred_raw;
%     else
%         q_ref_pred = alphaQref * q_ref_pred_raw + ...
%                      (1 - alphaQref) * this.prevQrefPred;
%     end
% 
%     q_ref_pred = max(0, min(1, q_ref_pred));
% 
%     this.prevQrefPred = q_ref_pred;
% 
%     %% =========================================================
%     % 4) error predicho de intención
%     % =========================================================
%     err_pred = q_ref_pred - q;
%     err_pred = max(-1, min(1, err_pred));
% 
%     %% =========================================================
%     % 5) dq = q(t) - q(t-1)
%     % =========================================================
%     if isempty(this.prevQ)
%         dq = zeros(4,1);
%     else
%         dq = q - this.prevQ;
%     end
% 
%     dq = max(-1, min(1, dq));
%     this.prevQ = q;
% 
%     %% =========================================================
%     % 6) estado final
%     % =========================================================
%     state = [emg; q; q_ref_pred; err_pred; dq];
% 
%     % %% =========================================================
%     % % 6) Estado con historial corto
%     % % =========================================================
%     % % Bloque cinemático/intención actual:
%     % % [q; q_ref_pred; err_pred; dq] = 16x1
%     % kinNow = [q; q_ref_pred; err_pred; dq];
%     % 
%     % histLen = 3;
%     % 
%     % if isempty(this.stateHist)
%     %     % Inicializar historial repitiendo el primer estado
%     %     this.stateHist = repmat(kinNow, 1, histLen);
%     % else
%     %     % Desplazar historial:
%     %     % columna 1 = actual
%     %     % columna 2 = t-1
%     %     % columna 3 = t-2
%     %     this.stateHist = [kinNow, this.stateHist(:,1:histLen-1)];
%     % end
%     % 
%     % histVec = this.stateHist(:);
%     % 
%     % state = [emg; histVec];
% 
%     %% =========================================================
%     % 7) safety check
%     % =========================================================
%     a = this.getObservationInfo;
% 
%     try
%         assert(length(state) == length(a.LowerLimit), ...
%             'state dimension does not match ObservationInfo')
% 
%         assert(all(state >= a.LowerLimit) && all(state <= a.UpperLimit), ...
%             'state outside of range')
% 
%     catch
%         this.prosthesis.stop();
% 
%         fprintf('\n[STATE DEBUG]\n');
%         fprintf('length(state)=%d\n', length(state));
%         fprintf('length(LowerLimit)=%d\n', length(a.LowerLimit));
%         fprintf('length(UpperLimit)=%d\n', length(a.UpperLimit));
% 
%         if length(state) == length(a.LowerLimit)
%             fprintf('min(state-a.LowerLimit)=%.6f\n', min(state - a.LowerLimit));
%             fprintf('max(state-a.UpperLimit)=%.6f\n', max(state - a.UpperLimit));
%         else
%             fprintf('No se puede comparar state con Lower/UpperLimit por mismatch de dimensiones.\n');
%         end
% 
%         fprintf('q          = %s\n', mat2str(q',4));
%         fprintf('q_ref_pred = %s\n', mat2str(q_ref_pred',4));
%         fprintf('err_pred   = %s\n', mat2str(err_pred',4));
%         fprintf('dq         = %s\n', mat2str(dq',4));
% 
%         error('state outside of range');
%     end
% end
% 
% 
% 



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 56 estados %%%%%%%%%%%%%%%%%%%%%%%
% function state = calculateState(this, emg, motorData)
% % calculateState returns the normalized state:
% % [EMG features; q; q_ref; err = q_ref - q; dq]
% %
% % Dimensión:
% % 40 EMG + 4 q + 4 err + 4 dq = 52
% 
%     %% =========================================================
%     % 1) EMG features
%     % =========================================================
%     emg = this.featureCalculator(emg);   % expected 40x1
%     emg = emg(:);
% 
%     %% =========================================================
%     % 2) q actual
%     % =========================================================
%     if ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';   % 4x1
%     else
%         encRawMat = motorData;
% 
%         encMin = [-10, 0, -1, 0];
%         encMax = [175, 235, 485, 185];
% 
%         qMat = (encRawMat - encMin) ./ (encMax - encMin);
%         qMat = max(0, min(1, qMat));
%         q = qMat(end,:)';
%     end
% 
%     %% =========================================================
%     % 3) q_ref calibrado / señal débil de intención
%     % =========================================================
%     if ~isempty(this.flexConverted)
%         q_ref = this.flexConverted(end,:)';
%     elseif isempty(this.flexData)
%         q_ref = zeros(4,1);
%     else
%         flexRef = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
%         flexRef = max(0, min(1, flexRef));
%         q_ref = flexRef(end,:)';
%     end
% 
%     q_ref = max(0, min(1, q_ref));
% 
%     %% =========================================================
%     % 4) error de intención
%     % =========================================================
%     err = q_ref - q;
%     err = max(-1, min(1, err));
% 
%     %% =========================================================
%     % 5) dq = q(t) - q(t-1)
%     % =========================================================
%     if isempty(this.prevQ)
%         dq = zeros(4,1);
%     else
%         dq = q - this.prevQ;
%     end
% 
%     dq = max(-1, min(1, dq));
% 
%     this.prevQ = q;
% 
%     %% =========================================================
%     % 6) estado final
%     % =========================================================
%     %
%     % calculo de q_ref_pred y err_pred
%     %
% 
%     % q_ref_pred = predictQrefFromEMG(emg);
%     % err_pred = q_ref_pred - q;
%     % err_pred = max(-1, min(1, err_pred));
% 
%     %state = [emg; q; q_ref_pred; err_pred; dq];
%     state = [emg; q; q_ref; err; dq];
%     %state = [emg; q; err; dq];
% 
%     %% =========================================================
%     % 7) safety check
%     % =========================================================
%     a = this.getObservationInfo;
% 
%     try
%         assert(length(state) == length(a.LowerLimit), ...
%             'state dimension does not match ObservationInfo')
% 
%         assert(all(state >= a.LowerLimit) && all(state <= a.UpperLimit), ...
%             'state outside of range')
%     catch
%         this.prosthesis.stop();
% 
%         fprintf('\n[STATE DEBUG]\n');
%         fprintf('length(state)=%d\n', length(state));
%         fprintf('length(LowerLimit)=%d\n', length(a.LowerLimit));
%         fprintf('length(UpperLimit)=%d\n', length(a.UpperLimit));
% 
%         fprintf('min(state-a.LowerLimit)=%.6f\n', min(state - a.LowerLimit));
%         fprintf('max(state-a.UpperLimit)=%.6f\n', max(state - a.UpperLimit));
% 
%         fprintf('q     = %s\n', mat2str(q',4));
%         fprintf('q_ref = %s\n', mat2str(q_ref',4));
%         fprintf('err   = %s\n', mat2str(err',4));
%         fprintf('dq    = %s\n', mat2str(dq',4));
% 
%         error('state outside of range');
%     end
% end





% %%%%%%%%%%%%%%%%%%%%%%%%%%%% 48 INPUT [emg; q; dq] %%%%%%%%%%%
% function state = calculateState(this, emg, motorData)
% % calculateState returns the normalized state:
% % [EMG features; q; q_ref; err = q_ref - q; dq]
% 
%     % =========================================================
%     % 1) EMG features
%     % =========================================================
%     emg = this.featureCalculator(emg);   % expected 40x1
% 
%     % asegurar vector columna
%     emg = emg(:);
% 
%     % =========================================================
%     % 2) q actual (usar adjustEnc si ya fue calculado en step)
%     % =========================================================
%     if ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';   % 4x1
%     else
%         % fallback por seguridad
%         encRawMat = motorData;
% 
%         %normalizacion con pa/p99
%         encMin = [-10, 0, -1, 0];
%         encMax = [175, 235, 485, 185];
% 
%         qMat = (encRawMat - encMin) ./ (encMax - encMin);
%         qMat = max(0, min(1, qMat));
%         q = qMat(end,:)';
%     end
% 
%     % =========================================================
%     % 3) referencia q_ref desde glove
%     % =========================================================
%     if isempty(this.flexData)
%         q_ref = zeros(4,1);
%     else
%         flexRef = this.flexJoined_scaler(reduceFlexDimension(this.flexData)); % Nx4
%         flexRef = max(0, min(1, flexRef));
%         q_ref = flexRef(end,:)';
%     end
% 
%     % =========================================================
%     % 4) error
%     % =========================================================
%     err = q_ref - q;
%     err = max(-1, min(1, err));
% 
%     % =========================================================
%     % 5) dq = q(t) - q(t-1)
%     % =========================================================
%     if isempty(this.prevQ)
%         dq = zeros(4,1);
%     else
%         dq = q - this.prevQ;
%     end
% 
%     % opcional: limitar dq a rango razonable
%     dq = max(-1, min(1, dq));
% 
%     % actualizar memoria
%     this.prevQ = q;
% 
%     % =========================================================
%     % 6) estado final
%     % nuevo estado: [emg; q; dq]
%     % =========================================================
%     state = [emg; q; dq];
% 
%     % =========================================================
%     % 7) safety check
%     % =========================================================
%     a = this.getObservationInfo;
%     try
%         assert(all(state >= a.LowerLimit) && all(state <= a.UpperLimit), ...
%             'state outside of range')
%     catch
%         this.prosthesis.stop();
% 
%         fprintf('\n[STATE DEBUG]\n');
%         fprintf('min(state-a.LowerLimit)=%.6f\n', min(state - a.LowerLimit));
%         fprintf('max(state-a.UpperLimit)=%.6f\n', max(state - a.UpperLimit));
% 
%         fprintf('q     = %s\n', mat2str(q',4));
%         fprintf('q_ref = %s\n', mat2str(q_ref',4));
%         fprintf('err   = %s\n', mat2str(err',4));
%         fprintf('dq    = %s\n', mat2str(dq',4));
% 
%         error('state outside of range');
%     end
% end




% %%%%%%%%%%%%%%%%%%%%%%%%%%% 52 INPUT [emg; q; err; dq] %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% function state = calculateState(this, emg, motorData)
% % calculateState returns the normalized state:
% % [EMG features; current prosthesis state q; tracking error err = q_ref - q; dq]
% 
%     % 1) EMG features
%     emg = this.featureCalculator(emg);   % expected 40x1
% 
%     % 2) q desde encoder crudo normalizado por motor
%     encRawMat = motorData;
% 
%     % Rangos calibrados provisionalmente
%     encMin = [0 0 -5 -10];
%     encMax = [250 320 120 340];
% 
%     qMat = (encRawMat - encMin) ./ (encMax - encMin);
%     qMat = max(0, min(1, qMat));
%     q = qMat(end,:)';   % 4x1
% 
%     % 3) referencia q_ref desde glove
%     if isempty(this.flexData)
%         q_ref = zeros(4,1);
%     else
%         flexRef = this.flexJoined_scaler(reduceFlexDimension(this.flexData)); % Nx4
%         flexRef = max(0, min(1, flexRef));
%         q_ref = flexRef(end,:)';
%     end
% 
%     % 4) error
%     err = q_ref - q;
%     err = max(-1, min(1, err));
% 
%     % 5) dq = q(t) - q(t-1)
%     if isempty(this.prevQ)
%         dq = zeros(4,1);
%     else
%         dq = q - this.prevQ;
%     end
% 
%     % actualizar memoria
%     this.prevQ = q;
% 
%     % 6) estado final
%     state = [emg; q; err; dq];
% 
%     % 7) safety check
%     a = this.getObservationInfo;
%     try
%         assert(all(state >= a.LowerLimit) && all(state <= a.UpperLimit), ...
%             'state outside of range')
%     catch
%         this.prosthesis.stop();
% 
%         fprintf('\n[STATE DEBUG]\n');
%         fprintf('min(state-a.LowerLimit)=%.6f\n', min(state - a.LowerLimit));
%         fprintf('max(state-a.UpperLimit)=%.6f\n', max(state - a.UpperLimit));
% 
%         fprintf('q = %s\n', mat2str(q',4));
%         fprintf('q_ref = %s\n', mat2str(q_ref',4));
%         fprintf('err = %s\n', mat2str(err',4));
%         fprintf('dq = %s\n', mat2str(dq',4));
% 
%         error('state outside of range');
%     end
% end
% 
% 









%--------------------------------------------------------------------------------------------

% function state = calculateState(this, emg, motorData)
% % calculateState returns the normalized state:
% % [EMG features; current prosthesis state q; tracking error err = q_ref - q]
% 
%     % 1) EMG features
%     emg = this.featureCalculator(emg);   % 40x1
% 
%     % 2) q desde encoder crudo normalizado por motor
%     encRawMat = motorData;   % Nx4
% 
%     % Ajuste provisional con rangos realistas observados
%     encMin = [0 0 -5 -10];
%     encMax = [250 320 120 340];
% 
%     qMat = (encRawMat - encMin) ./ (encMax - encMin);
%     qMat = max(0, min(1, qMat));
%     q = qMat(end,:)';   % 4x1
% 
%     % 3) referencia q_ref desde glove
%     if isempty(this.flexData)
%         q_ref = zeros(4,1);
%     else
%         flexRef = this.flexJoined_scaler(reduceFlexDimension(this.flexData)); % Nx4
%         flexRef = max(0, min(1, flexRef));
%         q_ref = flexRef(end,:)';
%     end
% 
%     % 4) error
%     err = q_ref - q;
%     err = max(-1, min(1, err));
% 
%     % 5) estado final
%     state = [emg; q; err];
% 
%     % 6) safety check
%     a = this.getObservationInfo;
%     try
%         assert(all(state >= a.LowerLimit) && all(state <= a.UpperLimit), ...
%             'state outside of range')
%     catch
%         this.prosthesis.stop();
% 
%         fprintf('\n[STATE DEBUG]\n');
%         fprintf('min(state-a.LowerLimit)=%.6f\n', min(state - a.LowerLimit));
%         fprintf('max(state-a.UpperLimit)=%.6f\n', max(state - a.UpperLimit));
% 
%         fprintf('q = %s\n', mat2str(q',4));
%         fprintf('q_ref = %s\n', mat2str(q_ref',4));
%         fprintf('err = %s\n', mat2str(err',4));
% 
%         error('state outside of range');
%     end
% end


%--------------------------------------------------------------------------------------------

%{ ANTES DESCOMENTADO
%function state = calculateState(this, emg, motorData)
%obj.calculateState returns the current state of the prosthesis. It
%requires the EMG and cinematic data. The state uses the lattest cinematic
%info. Output is normilized
%
%# Inputs
%
%# Outputs
%* state        -F-by-1 feature state vector. It has EMG feature data and
%               the last motor data
%

% # ---- emg feature extraction. Applies the bag of functions to the emg
% raw signal.
% emg = this.featureCalculator(emg); % E-by-8 -> F-by-1
% 
% enc = this.encoderNormCalculator(motorData(end, :)');
% 
% state = [emg; enc];
% 
% a = this.getObservationInfo;
% try
%     assert(all(state > a.LowerLimit) && all(state < a.UpperLimit), ...
%         'state outside of range')
% catch
%     this.prosthesis.stop();
% end
% end
%}