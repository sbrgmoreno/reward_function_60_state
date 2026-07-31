function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
%function [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%      VERSION v0     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%function [reward, rewardVector, action] = reward_v0_tracking(this, action)
% ===========================
% Reward v0: Tracking puro (baseline)
% - Sin PBRS
% - Sin progreso
% - Sin bonos
% - Sin penalizaciones heurísticas por dirección/suavidad/inactividad
% - Solo: minimizar error entre posFlex y flexConv(t)
% ===========================

% % ---- (1) Obtener referencia del dataset en este step: flexConv
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% 
% % ---- (2) Obtener estado actual de motores y convertir a flex normalizada: posFlex
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% % ---- (3) Error por motor (tracking): diff = posFlex - target
% diff = posFlex - flexConv(end, :);      % 1x4
% 
% % ---- (4) Métrica escalar del error (baseline): MSE (mean squared error)
% mse = mean(diff.^2);                    % escalar
% %%%%%%%%%%%%%%%%%%%------------------------------------------%%%%%%%%%%%%%%
% %--------------------------------------------------------------------------
% meanAbsDist = mean(abs(diff));  % más interpretable que mse
% %--------------------------------------------------------------------------
% %%%%%%%%%%%%%%%%%%%------------------------------------------%%%%%%%%%%%%%%
% 
% % ---- (5) Reward base: negativo del error (minimizar mse)
% k_d = 1.0;                              % escala inicial (igual que opts.k en v5)
% rewardRaw = -k_d * mse;                 % escalar
% 
% % ---- (6) Sin clipping en v0 (para ver comportamiento real del error)
% reward = rewardRaw;
% 
% % ---- (7) rewardVector (para compatibilidad): descomposición por motor
% % Aquí lo hacemos como contribución negativa por motor (opcional, pero útil)
% rewardVector = -k_d * (diff.^2);        % 1x4
% 
% % ---- (8) DEBUG (opcional)
% if this.c == 1
%     fprintf("---- NEW EP (v0) ----\n");
% end
% if mod(this.c,10)==0
%     distanceAbs = abs(diff);
%     meanAbsDist = mean(distanceAbs);
%     fprintf("c=%d reward=%.6f mse=%.6f | meanAbsDist=%.4f | minAbsDist=%.4f\n", ...
%         this.c, reward, mse, meanAbsDist, min(distanceAbs));
% end
% 
% % Guardar métricas en el entorno
% this.meanDistStep = meanAbsDist;
% this.mseStep = mse;
% this.successStep = all(abs(diff) < 0.03);
% 
% end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
 
 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%      VERSION v0.1   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 

%function [reward, rewardVector, action] = reward_v01_tracking_progress(this, action, ~)
% ===========================
% Reward v0.1: Tracking + Progreso
% - Base: -k_d * mse
% - Progreso: k_p * (mse_prev - mse) con clamp
% - Sin PBRS, sin bonuses, sin tanh
% - Registra métricas: meanDistStep, mseStep, successStep
% ===========================

% persistent prevMSE
% 
% % ---- RESET por episodio
% % this.c es el contador de steps dentro del episodio (tu Env lo usa así)
% if this.c == 1
%     prevMSE = NaN;   % evita castigo artificial en el primer step
% end
% 
% % ---- (1) Referencia del dataset (q_ref) en este step
% % Nota: en tu implementación, flexConv(end,:) es el target de los 4 motores
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% 
% q_ref = flexConv(end, :);   % 1x4
% 
% % ---- (2) Estado actual (q) desde encoders
% pos = this.motorData(end, :);
% q   = this.flexJoined_scaler(encoder2Flex(pos));   % 1x4
% 
% % ---- (3) Error y métricas
% diff = q - q_ref;                % 1x4
% mse  = mean(diff.^2);            % escalar (tracking loss)
% meanAbsDist = mean(abs(diff));   % escalar (interpretación directa)
% successStep = all(abs(diff) < 0.03);
% 
% % ---- Guardar métricas en el entorno (para logs en step.m)
% this.meanDistStep = meanAbsDist;
% this.mseStep      = mse;
% this.successStep  = successStep;
% 
% % ---- (4) Término base (tracking)
% k_d = 1.0;
% baseTerm = -k_d * mse;
% 
% % ---- (5) Progreso temporal
% k_p = 80;  % punto de partida (si hay mucha varianza baja a 40-60)
% if isnan(prevMSE)
%     progressTerm = 0;
% else
%     progressTerm = k_p * (prevMSE - mse);
% end
% prevMSE = mse;
% 
% % Clamp del progreso para estabilidad (muy importante)
% progressTerm = max(min(progressTerm, 5), -5);
% 
% % ---- (6) Reward total
% rewardRaw = baseTerm + progressTerm;
% reward = rewardRaw;
% 
% % ---- (7) rewardVector (por motor) para compatibilidad/diagnóstico
% % contribución negativa por motor (error cuadrático por articulación)
% rewardVector = -k_d * (diff.^2);
% 
% % ---- Debug opcional (cada 10 steps)
% % if this.c == 1
% %     fprintf("---- NEW EP (v0.1) ----\n");
% % end
% % if mod(this.c,10)==0
% %     fprintf("c=%d base=%.6f prog=%.3f total=%.6f | mse=%.6f | meanAbsDist=%.4f | succ=%d\n", ...
% %         this.c, baseTerm, progressTerm, reward, mse, meanAbsDist, successStep);
% % end
% 
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%% VERSION 1 PBRS + CLIPPING  %%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 
%function [reward, rewardVector, action] = reward_v1_pbrs_minimal(this, action, ~)
% ==========================================================
% Reward v1 (Minimal): Tracking + PBRS + Smooth Clipping
% ----------------------------------------------------------
% r = -k_d * mse  +  k_s * (gamma*Phi(s') - Phi(s))
% Phi(s) = -log(1 + mse)
% reward = L * tanh(r_raw / L)
%
% - Sin bonuses heurísticos (precisión/estabilidad/etc.)
% - Sin término de progreso explícito (ya va implícito en PBRS)
% - Registra métricas: meanDistStep, mseStep, successStep
% ==========================================================

% persistent prevPhi
% 
% % ---- RESET por episodio
% if this.c == 1
%     prevPhi = 0;
% end
% 
% % ---- (1) Referencia (q_ref) del dataset en este step
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% q_ref = flexConv(end, :);  % 1x4
% 
% % ---- (2) Estado actual (q) desde encoders
% pos = this.motorData(end, :);
% q   = this.flexJoined_scaler(encoder2Flex(pos));  % 1x4
% 
% % ---- (3) Error y métricas
% diff = q - q_ref;              % 1x4
% mse  = mean(diff.^2);          % escalar
% meanAbsDist = mean(abs(diff)); % escalar (más interpretable)
% successStep = all(abs(diff) < 0.03);
% 
% % ---- Guardar métricas en el entorno (para logs en step.m)
% this.meanDistStep = meanAbsDist;
% this.mseStep      = mse;
% this.successStep  = successStep;
% 
% % ---- (4) Parámetros (iniciales recomendados)
% k_d   = 1.0;    % peso del tracking (base)
% gamma = 0.99;   % para PBRS
% k_s   = 10;     % peso del shaping PBRS (sube a 20 si señal débil)
% L     = 10;     % límite de clipping suave (10 o 20)
% 
% % ---- (5) Término base (tracking)
% baseTerm = -k_d * mse;
% 
% % ---- (6) Potencial y PBRS
% phi = -log(1 + mse);                 % Phi(s')
% shapingTerm = k_s * (gamma*phi - prevPhi);
% prevPhi = phi;
% 
% % ---- (7) Reward total + clipping suave
% rewardRaw = baseTerm + shapingTerm;
% reward = L * tanh(rewardRaw / L);
% 
% % ---- (8) rewardVector (por motor) para compatibilidad/diagnóstico
% rewardVector = -k_d * (diff.^2);     % contribución negativa por articulación
% 
% % ---- Debug opcional (cada 10 steps)
% % if this.c == 1
% %     fprintf("---- NEW EP (v1 PBRS minimal) ----\n");
% % end
% % if mod(this.c,10)==0
% %     fprintf("c=%d base=%.6f shape=%.6f raw=%.6f final=%.6f | mse=%.6f | meanAbs=%.4f | succ=%d\n", ...
% %         this.c, baseTerm, shapingTerm, rewardRaw, reward, mse, meanAbsDist, successStep);
% % end
% 
% end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%% VERSION 1.1 PBRS + CLIPPING + BONUS POR PREPOSICION    %%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 
% %function [reward, rewardVector, action] = reward_v11_pbrs_precision(this, action, ~)
% % ==========================================================
% % Reward v1.1: Stronger Tracking + PBRS + Soft Precision Bonus + Clipping
% % ----------------------------------------------------------
% % r = -k_d*mse + k_s*(gamma*Phi(s') - Phi(s)) + k_prec*exp(-alpha*mse)
% % Phi(s) = -log(1 + mse)
% % reward = L * tanh(r_raw / L)
% %
% % - Mantiene estabilidad (clipping)
% % - Aumenta presión por reducir error (k_d alto)
% % - Añade empuje suave hacia precisión fina (bonus continuo)
% % - Registra métricas: meanDistStep, mseStep, successStep
% % ==========================================================
% 
% persistent prevPhi
% 
% % ---- RESET por episodio
% if this.c == 1
%     prevPhi = 0;
% end
% 
% % ---- (1) Referencia (q_ref) del dataset en este step
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% q_ref = flexConv(end, :);  % 1x4
% 
% % ---- (2) Estado actual (q) desde encoders
% pos = this.motorData(end, :);
% q   = this.flexJoined_scaler(encoder2Flex(pos));  % 1x4
% 
% % ---- (3) Error y métricas
% diff = q - q_ref;              % 1x4
% mse  = mean(diff.^2);          % escalar
% meanAbsDist = mean(abs(diff)); % escalar
% successStep = all(abs(diff) < 0.03);
% 
% % ---- Guardar métricas en el entorno (para logs en step.m)
% this.meanDistStep = meanAbsDist;
% this.mseStep      = mse;
% this.successStep  = successStep;
% 
% % ---- (4) Parámetros (v1.1 recomendados)
% k_d   = 8.0;     % ↑ más presión por tracking (prueba 5..12)
% gamma = 0.99;    % PBRS
% k_s   = 10.0;    % shaping PBRS (mantener para estabilidad)
% 
% % Bonus suave de precisión (empuja refinamiento)
% k_prec = 1.5;    % prueba 1..3
% alpha  = 60;     % sensibilidad (30..120). Mayor => bonus solo cuando mse es pequeño
% 
% % Clipping suave
% L = 12;          % 10..20 (sube si sientes mucha saturación)
% 
% % ---- (5) Término base (tracking fuerte)
% baseTerm = -k_d * mse;
% 
% % ---- (6) Potencial y PBRS
% phi = -log(1 + mse);                 % Phi(s')
% shapingTerm = k_s * (gamma*phi - prevPhi);
% prevPhi = phi;
% 
% % ---- (7) Bonus suave de precisión
% precisionBonus = k_prec * exp(-alpha * mse);
% 
% % ---- (8) Reward total + clipping
% rewardRaw = baseTerm + shapingTerm + precisionBonus;
% reward = L * tanh(rewardRaw / L);
% 
% % ---- (9) rewardVector (por motor) para compatibilidad/diagnóstico
% rewardVector = -k_d * (diff.^2);
% 
% % ---- Debug opcional
% % if this.c == 1
% %     fprintf("---- NEW EP (v1.1 PBRS+precision) ----\n");
% % end
% % if mod(this.c,10)==0
% %     fprintf("c=%d base=%.6f shape=%.6f prec=%.6f raw=%.6f final=%.6f | mse=%.6f | meanAbs=%.4f | succ=%d\n", ...
% %         this.c, baseTerm, shapingTerm, precisionBonus, rewardRaw, reward, mse, meanAbsDist, successStep);
% % end
% 
% end
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 

% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%% %%      VERSION 2   tipo delta-error dominante + clipping%%%%%%%%%%%%%
% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 
% 
% %function [reward, rewardVector, action] = reward_v2_progress_dominant(this, action, ~)
% % ==========================================================
% % Reward v2: Progress-Dominant (Tracking + Delta-Error + Clipping)
% % ----------------------------------------------------------
% % r = -k_d*mse + k_p*(mse_prev - mse) - k_bad*max(0, mse - mse_prev)
% % reward = L * tanh(r_raw / L)
% %
% % Objetivo: forzar mejora step-a-step (progreso explícito).
% % ==========================================================
% 
% persistent prevMSE
% 
% % ---- RESET por episodio
% if this.c == 1
%     prevMSE = NaN; % evita castigo artificial al primer step
% end
% 
% % ---- (1) Referencia (q_ref) del dataset en este step
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% q_ref = flexConv(end, :);  % 1x4
% 
% % ---- (2) Estado actual (q) desde encoders
% pos = this.motorData(end, :);
% q   = this.flexJoined_scaler(encoder2Flex(pos));  % 1x4
% 
% % ---- (3) Error y métricas
% diff = q - q_ref;              % 1x4
% mse  = mean(diff.^2);          % escalar
% meanAbsDist = mean(abs(diff)); % escalar
% successStep = all(abs(diff) < 0.03);
% 
% % ---- Guardar métricas en el entorno (para logs en step.m)
% this.meanDistStep = meanAbsDist;
% this.mseStep      = mse;
% this.successStep  = successStep;
% 
% % ---- (4) Parámetros (iniciales recomendados)
% k_d   = 1.0;      % tracking base (suave)
% k_p   = 250.0;    % progreso dominante (prueba 150..400)
% k_bad = 120.0;    % castigo si empeora (prueba 60..200)
% 
% L = 12;           % clipping suave (10..20)
% 
% % ---- (5) Términos de reward
% baseTerm = -k_d * mse;
% 
% if isnan(prevMSE)
%     delta = 0;
% else
%     delta = (prevMSE - mse);   % positivo si mejora
% end
% 
% progressTerm = k_p * delta;
% 
% % Penaliza cuando empeora
% if isnan(prevMSE)
%     worsen = 0;
% else
%     worsen = max(0, mse - prevMSE);
% end
% badTerm = -k_bad * worsen;
% 
% % Actualizar memoria
% prevMSE = mse;
% 
% % ---- (6) Reward total + clipping
% rewardRaw = baseTerm + progressTerm + badTerm;
% reward = L * tanh(rewardRaw / L);
% 
% % ---- (7) rewardVector (por motor) para compatibilidad/diagnóstico
% % (solo componente base por articulación)
% rewardVector = -k_d * (diff.^2);
% 
% % ---- Debug opcional
% % if this.c == 1
% %     fprintf("---- NEW EP (v2 Progress Dominant) ----\n");
% % end
% % if mod(this.c,10)==0
% %     fprintf("c=%d base=%.6f prog=%.6f bad=%.6f raw=%.6f final=%.6f | mse=%.6f | meanAbs=%.4f\n", ...
% %         this.c, baseTerm, progressTerm, badTerm, rewardRaw, reward, mse, meanAbsDist);
% % end
% 
% end
% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 


% 
% persistent previousPosFlex inactiveSteps
% 
% if isempty(previousPosFlex)
%     previousPosFlex = zeros(size(action)); % Inicializa el registro de posición
% end
% if isempty(inactiveSteps)
%     inactiveSteps = 0; % Inicializa el contador de inactividad
% end
% 
% %% Configuración de recompensas
% opts.k = 3; % Penalización suavizada por distancia
% rewards.dirInverse = -5; % Penalización por moverse en dirección incorrecta
% rewards.wrongStop = -15; % Penalización por detenerse incorrectamente
% rewards.goodMove = 15; % Recompensa por moverse en la dirección correcta
% rewards.goodMove2 = 1;
% rewards.inactivityPenalty = -2; % Penalización base por inactividad
% rewards.moveIncentive = 5; % Incentivo por moverse
% rewards.precisionBonus = 10; % Bonificación por precisión
% rewards.smoothnessPenalty = -3; % Penaliza cambios bruscos
% rewards.efficiencyBonus = 3; % Bonificación por movimientos suaves
% 
% rewardVector = zeros(1, 4);
% 
% %% Lectura del estado actual
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% % disp('posision motor')
% % disp(pos)
% % disp('previousPosFlex')
% % disp(previousPosFlex)
% % disp('posFlex')
% % disp(posFlex)
% % disp('flexConv')
% % disp(flexConv)
% %% Evaluación de recompensa por cada motor
% for i = 1:length(action)
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;  % Mover hacia adelante
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1; % Mover hacia atrás
%     else
%         correctAction = 0;  % Mantenerse en su lugar
%     end
% 
%     % Aplicar recompensas y penalizaciones
%     if action(i) == correctAction
%         if action(i) ~= 0
%             rewardVector(i) = rewards.goodMove;
%         else
%             rewardVector(i) = rewards.goodMove2;
%         end
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     % Calcular la pendiente del movimiento
%     slope = (posFlex(i) - previousPosFlex(i));
% 
%     % Penalizar cambios bruscos con menor impacto
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
% 
%     % Bonificar movimientos eficientes con menor impacto
%     if abs(slope) > 0.01 && abs(slope) < 0.5
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% 
% % Actualizar el registro de posición
% previousPosFlex = posFlex;
% 
% %% Penalizacion acumulada por inactividad
% if all(action == 0) && correctAction ~= 0  % Si todas las acciones son cero (no movimiento)
%     inactiveSteps = inactiveSteps + 1; % Incrementar el contador de inactividad
%     penalty = rewards.inactivityPenalty * inactiveSteps; % Penalización acumulada
%     rewardVector = rewardVector + penalty; % Aplicar la penalización acumulada
% else
%     inactiveSteps = 0; % Reiniciar el contador de inactividad si se mueve
% end
% 
% % Incentivar movimiento si el agente no se queda inactivo
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% % Penalización más moderada por distancia usando raíz cuadrada
% distance = abs(posFlex - flexConv(end, :));
% rewardVector = rewardVector - sqrt(distance) .* opts.k;
% 
% % Bonificación suavizada si la distancia es menor a un umbral
% precisionMask = distance < 0.05; % Si la distancia es menor a 5% del rango
% rewardVector(precisionMask) = rewardVector(precisionMask) + rewards.precisionBonus / 2;
% 
% % Calcular la recompensa total con menor varianza
% reward = mean(rewardVector);
% 
% end


%--------------------------------------------------------------------------
%--------------------------------------------------------------------------
% persistent previousPosFlex inactiveSteps previousPhi
% 
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% 
% opts.k = 3;
% rewards.dirInverse = -5;
% rewards.wrongStop = -15;
% rewards.goodMove = 15;
% rewards.goodMove2 = 1;
% rewards.inactivityPenalty = -2;
% rewards.moveIncentive = 5;
% rewards.precisionBonus = 10;
% rewards.smoothnessPenalty = -3;
% rewards.efficiencyBonus = 3;
% baseShapingGain = 6;
% gamma = 0.99;
% 
% rewardVector = zeros(1, 4);
% 
% % Estado actual
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% % Recompensas motor por motor
% for i = 1:length(action)
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
% 
%     if abs(slope) > 0.01 && abs(slope) < 0.5
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% 
% previousPosFlex = posFlex;
% 
% % Penalización por inactividad
% if all(action == 0) && correctAction ~= 0
%     inactiveSteps = inactiveSteps + 1;
%     penalty = rewards.inactivityPenalty * inactiveSteps;
%     rewardVector = rewardVector + penalty;
% else
%     inactiveSteps = 0;
% end
% 
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% distance = abs(posFlex - flexConv(end, :));
% rewardVector = rewardVector - sqrt(distance) .* opts.k;
% 
% precisionMask = distance < 0.05;
% rewardVector(precisionMask) = rewardVector(precisionMask) + rewards.precisionBonus / 2;
% 
% baseReward = mean(rewardVector);
% 
% %% 📐 Shaping: función de potencial y ajuste
% range = [4092 2046 1023 2046];  % rangos de normalización por motor
% normDiff = (posFlex - flexConv(end, :)) ./ range;
% phiCurrent = -log(1 + mean(normDiff .^ 2));  % función de potencial logarítmica
% 
% shapingTerm = baseShapingGain * (gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% reward = baseReward + shapingTerm;
% end
%--------------------------------------------------------------------------
%--------------------------------------------------------------------------

% persistent previousPosFlex inactiveSteps previousPhi
% 
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% 
% %% Configuración
% opts.k = 3;
% gamma = 0.99;
% baseShapingGain = 6;
% clipLimit = 100;  % Límite para el clipping
% 
% % Recompensas
% rewards.dirInverse = -5;
% rewards.wrongStop = -15;
% rewards.goodMove = 15;
% rewards.goodMove2 = 1;
% rewards.inactivityPenalty = -2;
% rewards.moveIncentive = 5;
% rewards.precisionBonus = 10;
% rewards.smoothnessPenalty = -3;
% rewards.efficiencyBonus = 3;
% 
% rewardVector = zeros(1, 4);
% 
% %% Estado actual
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% %% Recompensas heurísticas motor por motor
% for i = 1:length(action)
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     % Suavidad
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
% 
%     % Eficiencia
%     if abs(slope) > 0.01 && abs(slope) < 0.5
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% 
% previousPosFlex = posFlex;
% 
% %% Penalización por inactividad
% if all(action == 0) && any(abs(posFlex - flexConv(end, :)) > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     penalty = rewards.inactivityPenalty * inactiveSteps;
%     rewardVector = rewardVector + penalty;
% else
%     inactiveSteps = 0;
% end
% 
% % Incentivar movimiento
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% % Penalización por distancia
% distance = abs(posFlex - flexConv(end, :));
% rewardVector = rewardVector - sqrt(distance) .* opts.k;
% 
% % Bonificación por precisión
% precisionMask = distance < 0.05;
% rewardVector(precisionMask) = rewardVector(precisionMask) + rewards.precisionBonus / 2;
% 
% %% Recompensa base
% baseReward = mean(rewardVector);
% 
% %% Shaping con función de potencial logarítmica
% range = [4092 2046 1023 2046];  % rangos de normalización por motor
% normDiff = (posFlex - flexConv(end, :)) ./ range;
% phiCurrent = -log(1 + mean(normDiff .^ 2));
% 
% shapingTerm = baseShapingGain * (gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% rewardRaw = baseReward + shapingTerm;
% 
% %% Clipping suave
% reward = clipLimit * tanh(rewardRaw / clipLimit);
% end
%--------------------------------------------------------------------------
%--------------------------------------------------------------------------

% persistent previousPosFlex inactiveSteps previousPhi performanceWindow
% 
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% if isempty(performanceWindow), performanceWindow = zeros(1, 50); end
% 
% %% Parámetros
% opts.k = 3;
% gamma = 0.99;
% baseShapingGain = 6;
% clipLimit = 100;
% 
% rewards = struct( ...
%     "dirInverse", -5, ...
%     "wrongStop", -15, ...
%     "goodMove", 15, ...
%     "goodMove2", 1, ...
%     "inactivityPenalty", -2, ...
%     "moveIncentive", 5, ...
%     "precisionBonus", 10, ...
%     "smoothnessPenalty", -3, ...
%     "efficiencyBonus", 3, ...
%     "energyPenaltyWeight", -1.5 ...
% );
% 
% rewardVector = zeros(1, 4);
% 
% %% Estado actual
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% %% Recompensas por acción motor por motor
% for i = 1:length(action)
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     % Suavidad y eficiencia
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
%     if abs(slope) > 0.01 && abs(slope) < 0.5
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% previousPosFlex = posFlex;
% 
% %% Penalización por inactividad
% if all(action == 0) && any(abs(posFlex - flexConv(end, :)) > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     penalty = rewards.inactivityPenalty * inactiveSteps;
%     rewardVector = rewardVector + penalty;
% else
%     inactiveSteps = 0;
% end
% 
% %% Incentivo por moverse
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% %% Penalización por distancia
% distance = abs(posFlex - flexConv(end, :));
% scaledDist = sqrt(distance);
% rewardVector = rewardVector - scaledDist .* opts.k;
% 
% %% Bonificación por precisión (Gauss adaptativa)
% sigma = max(0.01, mean(distance) * 0.5);  % Adaptar la sigma a la dificultad actual
% precisionBonus = rewards.precisionBonus * exp(-(distance.^2) / (2 * sigma^2));
% rewardVector = rewardVector + precisionBonus;
% 
% %% Penalización por energía
% energyPenalty = rewards.energyPenaltyWeight * mean(abs(action));
% rewardVector = rewardVector + energyPenalty;
% 
% %% Recompensa base
% baseReward = mean(rewardVector);
% 
% %% Reward shaping
% range = [4092 2046 1023 2046];
% normDiff = (posFlex - flexConv(end, :)) ./ range;
% phiCurrent = -log(1 + mean(normDiff .^ 2));
% 
% % Shaping adaptativo con performance reciente
% progressDelta = mean(previousPhi - phiCurrent);  % puede ser negativo
% performanceWindow = [performanceWindow(2:end), progressDelta];
% progressFactor = min(1.5, max(0.1, mean(performanceWindow) * 50)); % controlado
% shapingGain = baseShapingGain * progressFactor;
% 
% % Shaping term
% shapingTerm = shapingGain * (gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% rewardRaw = baseReward + shapingTerm;
% 
% %% Clipping suave
% reward = clipLimit * tanh(rewardRaw / clipLimit);
% end
% --------------------------------------------------------------------------
% --------------------------------------------------------------------------
% 
% persistent previousPosFlex inactiveSteps previousPhi
% 
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% 
% %% Parámetros de recompensa
% opts.k = 3;  % penalización por distancia
% opts.gamma = 0.99;
% opts.shapingGain = 6;
% opts.clipLimit = 100;
% range = [4092 2046 1023 2046];  % rango para normalización de motores
% 
% rewards.dirInverse = -5;
% rewards.wrongStop = -15;
% rewards.goodMove = 15;
% rewards.goodMove2 = 1;
% rewards.inactivityPenalty = -2;
% rewards.moveIncentive = 5;
% rewards.precisionBonus = 10;
% rewards.smoothnessPenalty = -3;
% rewards.efficiencyBonus = 3;
% 
% rewardVector = zeros(1, length(action));
% 
% %% Estado actual
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% %% Recompensa heurística motor a motor
% for i = 1:length(action)
%     % Determinar dirección correcta
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     % Aplicar recompensa según dirección
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     % Suavidad y eficiencia
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
%     if abs(slope) > 0.01 && abs(slope) < 0.5
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% 
% previousPosFlex = posFlex;
% 
% %% Penalización acumulada por inactividad
% if all(action == 0) && any(abs(posFlex - flexConv(end, :)) > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     penalty = rewards.inactivityPenalty * inactiveSteps;
%     rewardVector = rewardVector + penalty;
% else
%     inactiveSteps = 0;
% end
% 
% %% Incentivo por moverse
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% %% Penalización por distancia (raíz cuadrada)
% distance = abs(posFlex - flexConv(end, :));
% rewardVector = rewardVector - sqrt(distance) * opts.k;
% 
% %% Bonificación por precisión
% precisionMask = distance < 0.05;
% rewardVector(precisionMask) = rewardVector(precisionMask) + rewards.precisionBonus / 2;
% 
% %% Recompensa base
% baseReward = mean(rewardVector);
% 
% %% Reward shaping: potencial cuadrático normalizado
% normalizedDiff = (posFlex - flexConv(end, :)) ./ range;
% phiCurrent = -mean(normalizedDiff .^ 2);
% shapingTerm = opts.shapingGain * (opts.gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% %% Suma total con shaping
% rewardRaw = baseReward + shapingTerm;
% 
% %% Clipping suave con tanh
% reward = opts.clipLimit * tanh(rewardRaw / opts.clipLimit);
% end
%--------------------------------------------------------------------------
%--------------------------------------------------------------------------
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%% MEJOR %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% persistent previousPosFlex inactiveSteps previousPhi stepCount
% 
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% if isempty(stepCount), stepCount = 0; end
% 
% stepCount = stepCount + 1;
% 
% %Parámetros de recompensa
% opts.k = 2.5;                      % penalización de distancia
% opts.gamma = 0.99;                % factor de descuento
% opts.baseShapingGain = 6;        % ganancia base del shaping
% opts.clipLimit = 100;            % límite base de clipping
% range = [4092 2046 1023 2046];    % rango para normalizar errores
% 
% %Recompensas
% rewards = struct( ...
%     'dirInverse', -5, ...
%     'wrongStop', -15, ...
%     'goodMove', 15, ...
%     'goodMove2', 2, ...
%     'inactivityPenalty', -2, ...
%     'moveIncentive', 4, ...
%     'precisionBonus', 10, ...
%     'smoothnessPenalty', -2, ...
%     'efficiencyBonus', 3, ...
%     'stabilityBonus', 4 ...
% );
% 
% rewardVector = zeros(1, length(action));
% 
% %Estado actual
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% %Recompensas por motor
% for i = 1:length(action)
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
%     if abs(slope) > 0.01 && abs(slope) < 0.4
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% 
% previousPosFlex = posFlex;
% 
% %Penalización por inactividad
% if all(action == 0) && any(abs(posFlex - flexConv(end, :)) > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     penalty = rewards.inactivityPenalty * inactiveSteps;
%     rewardVector = rewardVector + penalty;
% else
%     inactiveSteps = 0;
% end
% 
% %Bonificación por moverse
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% %Penalización por distancia (suavizada)
% distance = abs(posFlex - flexConv(end, :));
% rewardVector = rewardVector - sqrt(distance) * opts.k;
% 
% %Bonificación por precisión
% precisionMask = distance < 0.03;
% rewardVector(precisionMask) = rewardVector(precisionMask) + rewards.precisionBonus;
% 
% %Bonificación por estabilidad (todos los motores en sincronía)
% if std(distance) < 0.01
%     rewardVector = rewardVector + rewards.stabilityBonus;
% end
% 
% %Recompensa base
% baseReward = mean(rewardVector);
% 
% %Shaping con función de potencial logarítmica
% normalizedDiff = (posFlex - flexConv(end, :)) ./ range;
% phiCurrent = -log(1 + mean(normalizedDiff .^ 2));
% 
% %Ganancia adaptativa que decae suavemente en el tiempo
% shapingGain = opts.baseShapingGain * exp(-0.0002 * stepCount);
% 
% shapingTerm = shapingGain * (opts.gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% %Reward shaping + Clipping dinámico
% rewardRaw = baseReward + shapingTerm;
% reward = opts.clipLimit * tanh(rewardRaw / opts.clipLimit);
% 
% end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%VERSION MEJORADA NUEVA
%%%%%%RECOMPENSA%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% persistent previousPosFlex inactiveSteps previousPhi
% 
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% 
% % Parámetros generales
% opts.k = 3;                    % Penalización por distancia
% opts.gamma = 0.99;
% opts.shapingGain = 6;
% opts.clipLimit = 100;
% opts.oscPenalty = 1.5;         % Penalización por oscilaciones
% range = [4092 2046 1023 2046]; % Rango de normalización por motor
% weights = [0.3 0.25 0.25 0.2]; % Pesos por motor
% 
% % Recompensas
% rewards = struct( ...
%     'dirInverse', -5, ...
%     'wrongStop', -15, ...
%     'goodMove', 15, ...
%     'goodMove2', 1, ...
%     'inactivityPenalty', -2, ...
%     'moveIncentive', 5, ...
%     'precisionBonus', 10, ...
%     'smoothnessPenalty', -3, ...
%     'efficiencyBonus', 3, ...
%     'finalPrecisionBonus', 15 ...
% );
% 
% rewardVector = zeros(1, length(action));
% 
% % Obtener estado actual
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% % Recompensa heurística motor a motor
% directionChanges = 0;
% for i = 1:length(action)
%     % Dirección correcta
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     % Recompensa base
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     % Suavidad y eficiencia
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
%     if abs(slope) > 0.01 && abs(slope) < 0.5
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% 
%     % Conteo de cambios de dirección
%     if sign(slope) ~= sign(previousPosFlex(i) - flexConv(end, i))
%         directionChanges = directionChanges + 1;
%     end
% end
% 
% previousPosFlex = posFlex;
% 
% % Penalización por inactividad
% if all(action == 0) && any(abs(posFlex - flexConv(end, :)) > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     rewardVector = rewardVector + rewards.inactivityPenalty * inactiveSteps;
% else
%     inactiveSteps = 0;
% end
% 
% % Incentivo por moverse
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% % Penalización por distancia
% distance = abs(posFlex - flexConv(end, :));
% rewardVector = rewardVector - sqrt(distance) * opts.k;
% 
% % Bonificación por precisión parcial
% precisionMask = distance < 0.05;
% rewardVector(precisionMask) = rewardVector(precisionMask) + rewards.precisionBonus / 2;
% 
% % Bonificación adicional si el error promedio final es muy bajo
% if mean(distance) < 0.03
%     rewardVector = rewardVector + rewards.finalPrecisionBonus;
% end
% 
% % Recompensa base total
% baseReward = mean(rewardVector);
% 
% % Función de potencial logarítmica ponderada
% normDiff = (posFlex - flexConv(end, :)) ./ range;
% phiCurrent = -log(1 + sum(weights .* (normDiff .^ 2)));
% 
% % Shaping con delta de potencial
% shapingTerm = opts.shapingGain * (opts.gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% % Penalización por oscilaciones
% oscPenalty = -opts.oscPenalty * directionChanges;
% 
% % Total sin clipping
% rewardRaw = baseReward + shapingTerm + oscPenalty;
% 
% % Clipping condicional
% if abs(rewardRaw) < opts.clipLimit
%     reward = rewardRaw;
% else
%     reward = opts.clipLimit * sign(rewardRaw);
% end
% end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     function [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
% % =========================================================================
% % V6: Phase-aware PBRS + Soft Saturation  (diseñada para superar V5)
% % Firma original: [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
% % =========================================================================
% 
%     % -------- Persistentes (como en tus versiones) --------
%     persistent previousPosFlex previousPhi prevDirSign stallCount
%     if isempty(previousPhi), previousPhi = 0; end
%     if isempty(stallCount),  stallCount  = 0; end
% 
%     % -------- 1) Leer estado/objetivo desde "this" --------
%     % Ajusta los nombres si en tu clase son diferentes.
%     posFlex  = getFirstProp(this, {'posFlex','PosFlex','currentPosFlex','flexState','stateFlex'});
%     flexConv = getFirstProp(this, {'flexConv','FlexConv','targetFlex','goalFlex','refFlex'});
% 
%     posFlex  = posFlex(:);
%     flexConv = flexConv(:);
%     n = numel(posFlex);
% 
%     if isempty(previousPosFlex), previousPosFlex = posFlex; end
%     if isempty(prevDirSign),     prevDirSign     = zeros(n,1); end
% 
%     % -------- 2) Parámetros (con defaults seguros) --------
%     gamma = getFirstProp(this, {'gamma','Gamma','discountFactor','DiscountFactor'}, 0.99);
% 
%     % Pesos por actuador (si ya tienes weights en tu clase, se usan)
%     w = getFirstProp(this, {'weights','w','motorWeights','W'}, ones(n,1));
%     w = w(:);
%     if numel(w) ~= n, w = ones(n,1); end
% 
%     % Puedes tener struct opts/rewards en tu clase; si existe se usa
%     opts = getFirstProp(this, {'opts','rewardOpts','rewardOptions'}, struct());
%     rewards = getFirstProp(this, {'rewards','rewardParams'}, struct()); %#ok<NASGU>
% 
%     % Defaults (ajusta según tu escala 0..1 o grados)
%     huberDelta     = getFieldOr(opts,'huberDelta',     0.05);  % robustez
%     stabilityEps   = getFieldOr(opts,'stabilityEps',   0.03);  % umbral de "ya llegué"
%     betaStability  = getFieldOr(opts,'betaStability',  0.50);  % cuánto vale sostener estable
%     lambdaOsc      = getFieldOr(opts,'lambdaOsc',      0.02);  % castigo oscilación
%     lambdaAct      = getFieldOr(opts,'lambdaAct',      0.01);  % castigo esfuerzo
%     stallTol       = getFieldOr(opts,'stallTol',       1e-3);  % mejora mínima
%     stallMax       = getFieldOr(opts,'stallMax',       8);     % pasos sin progreso
%     stallPenalty   = getFieldOr(opts,'stallPenalty',   0.05);  % penalización por estancamiento
%     stepCost       = getFieldOr(opts,'stepCost',       0.0);   % costo por paso (opcional)
%     Lsat           = getFieldOr(opts,'Lsat',           1.0);   % saturación suave
% 
%     % -------- 3) Reward "de tarea" (opcional) --------
%     % Si tu entorno tiene flags explícitos (success/fail), conecta aquí.
%     r_task = 0;
% 
%     % Ejemplo: "éxito" si todos los errores están bajo umbral
%     e = posFlex - flexConv;
%     isStableNow = all(abs(e) < stabilityEps);
%     if isStableNow
%         r_task = r_task + getFieldOr(opts,'R_success', 0.0);
%     end
% 
%     % -------- 4) Potencial Φ(s): progreso robusto + estabilidad --------
%     % Φ = -Σ w_i * Huber(e_i) + beta * I(estabilidad)
%     phiProgress = -sum(w .* huberLoss(e, huberDelta));
%     phiStab     = betaStability * double(isStableNow);
%     phiCurrent  = phiProgress + phiStab;
% 
%     % PBRS shaping
%     shapingTerm = gamma * phiCurrent - previousPhi;
% 
%     % -------- 5) Penalización por oscilación (chattering) --------
%     dir = sign(posFlex - previousPosFlex);                 % dirección real del cambio
%     dir(dir==0) = prevDirSign(dir==0);                     % evita ceros
%     directionChanges = sum(dir ~= prevDirSign);
%     p_osc = -lambdaOsc * directionChanges;
% 
%     % -------- 6) Penalización por esfuerzo --------
%     action = action(:);
%     p_act = -lambdaAct * sum(abs(action));
% 
%     % -------- 7) Penalización por estancamiento (stall) --------
%     prevErr = norm(previousPosFlex - flexConv, 1);
%     currErr = norm(posFlex - flexConv, 1);
%     improvement = prevErr - currErr;
% 
%     if improvement < stallTol
%         stallCount = stallCount + 1;
%     else
%         stallCount = max(stallCount - 1, 0);
%     end
% 
%     p_stall = 0;
%     if stallCount >= stallMax
%         p_stall = -stallPenalty;
%     end
% 
%     % -------- 8) Reward total (sin clipping duro) --------
%     r_raw = r_task + shapingTerm + p_osc + p_act + p_stall - stepCost;
% 
%     % Saturación suave (mejor que clipping para “superar V5”)
%     reward = Lsat * tanh( r_raw / max(Lsat, eps) );
% 
%     % -------- 9) rewardVector por actuador --------
%     % Distribuimos contribución por motor (útil para debug/plots).
%     % Base por motor: -w_i * huber(e_i)  (progreso)
%     % + un pequeño share del shaping global (para que sea interpretable)
%     rv_progress = -(w .* huberLoss(e, huberDelta));
%     rv_shapeShare = (shapingTerm / max(n,1)) * ones(n,1);
% 
%     % Penalizaciones globales repartidas (solo para lectura)
%     rv_penShare = ((p_osc + p_act + p_stall - stepCost) / max(n,1)) * ones(n,1);
% 
%     rewardVector = rv_progress + rv_shapeShare + rv_penShare;
% 
%     % -------- 10) Update persistentes --------
%     previousPosFlex = posFlex;
%     previousPhi     = phiCurrent;
%     prevDirSign     = dir;
% 
% end
% 
% % ================= Helpers =================
% 
% function val = getFirstProp(obj, names, default)
%     if nargin < 3, default = []; end
%     val = default;
%     for k = 1:numel(names)
%         nm = names{k};
%         try
%             if isprop(obj, nm)
%                 val = obj.(nm);
%                 if ~isempty(val), return; end
%             end
%         catch
%             % ignore y sigue
%         end
%         try
%             if isfield(obj, nm) %#ok<ISFLD>
%                 val = obj.(nm);
%                 if ~isempty(val), return; end
%             end
%         catch
%         end
%     end
% end
% 
% function v = getFieldOr(s, field, default)
%     v = default;
%     if isstruct(s) && isfield(s, field)
%         v = s.(field);
%     end
% end
% 
% function y = huberLoss(x, delta)
%     ax = abs(x);
%     y = zeros(size(x));
%     q = ax <= delta;
%     y(q)  = 0.5 * (x(q).^2);
%     y(~q) = delta * (ax(~q) - 0.5*delta);
% end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%FIX%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % ===========================
% % Reward v5: Shaping + Clipping (FIXED)
% % ===========================
% persistent previousPosFlex inactiveSteps previousPhi stepCount
% persistent prevMeanDist
% 
% % Init (first time)
% if isempty(prevMeanDist), prevMeanDist = 0; end
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% if isempty(stepCount), stepCount = 0; end
% 
% % ---- RESET por episodio (CRÍTICO)
% % En tu Env, this.c es el contador de steps dentro del episodio.
% % Si this.c==1 estamos en el primer step del episodio.
% if this.c == 1
%     previousPosFlex = zeros(size(action));
%     inactiveSteps = 0;
%     previousPhi = 0;
%     stepCount = 0;
%     % NO inicialices prevMeanDist en 0 (eso mete castigo artificial)
%     prevMeanDist = NaN;
% end
% 
% stepCount = stepCount + 1;
% 
% % Parámetros
% opts.k = 1.0;                    % penalización de distancia (suavizada)
% opts.gamma = 0.99;               % factor de descuento (para PBRS)
% opts.baseShapingGain = 20;       % 6 ganancia base del shaping
% opts.clipLimit = 20;            % límite base de clipping (puedes bajar a 10 si quieres ver más dinámica)
% % Nota: removemos 'range' porque posFlex y flexConv ya están en [0,1]
% 
% % Recompensas (por motor y globales)
% rewards = struct( ...
%     'dirInverse', -3, ...
%     'wrongStop', -6, ...
%     'goodMove', 15, ...
%     'goodMove2', 2, ...
%     'inactivityPenalty', -2, ...
%     'moveIncentive', 4, ...
%     'precisionBonus', 3, ...
%     'smoothnessPenalty', -2, ...
%     'efficiencyBonus', 3, ...
%     'stabilityBonus', 2 ...
% );
% 
% rewardVector = zeros(1, length(action));
% 
% % Estado actual (referencia glove y estado prótesis)
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% 
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% % ---------------------------
% % Recompensas por motor
% % ---------------------------
% for i = 1:length(action)
%     % Determinar acción correcta según tracking hacia flexConv
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     % Recompensa por dirección
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     % Penalización por suavidad (cambio brusco vs step anterior)
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
% 
%     % Bonus de eficiencia (movimiento pequeño pero útil)
%     if abs(slope) > 0.01 && abs(slope) < 0.4
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% 
% previousPosFlex = posFlex;
% 
% % ---------------------------
% % Penalización por inactividad
% % ---------------------------
% if all(action == 0) && any(abs(posFlex - flexConv(end, :)) > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     penalty = rewards.inactivityPenalty * inactiveSteps;
%     rewardVector = rewardVector + penalty;
% else
%     inactiveSteps = 0;
% end
% 
% % ---------------------------
% % Bonificación por moverse
% % ---------------------------
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% % ---------------------------
% % Penalización por distancia (suavizada con sqrt)
% % ---------------------------
% distance = abs(posFlex - flexConv(end, :));
% %-----------------------
% meanDist = mean(distance);
% 
% % Reward por progreso (si reduce el error => positivo)
% kProgress = 40;  % prueba 20..80
% if isnan(prevMeanDist)
%     progressTerm = 0;            % no penalizar el primer step
% else
%     progressTerm = kProgress * (prevMeanDist - meanDist);
% end
% 
% prevMeanDist = meanDist;
% 
% progressTerm = max(min(progressTerm, 5), -5);   % clamp en [-5, +5]
% %---------------------------
% 
% rewardVector = rewardVector - sqrt(distance) * opts.k;
% 
% 
% % ---------------------------
% % Bonificación por precisión
% % ---------------------------
% precisionMask = distance < 0.03;
% rewardVector(precisionMask) = rewardVector(precisionMask) + rewards.precisionBonus;
% 
% % ---------------------------
% % Bonificación por estabilidad (sincronía entre motores)
% % ---------------------------
% if std(distance) < 0.01
%     rewardVector = rewardVector + rewards.stabilityBonus;
% end
% 
% % Recompensa base (promedio por motor)
% baseReward = sum(rewardVector);   %mean(rewardVector);
% 
% % ---------------------------
% % Bonificación cuando esten cerca los motores
% % ---------------------------
% if all(distance < 0.03)
%     baseReward = baseReward + 60;   % bonus de éxito
% end
% 
% 
% % ---------------------------
% % PBRS: potencial (FIXED SCALE)
% % ---------------------------
% % Como posFlex y flexConv ya están normalizados en [0,1],
% % no dividas por rangos gigantes, porque aplastas el potencial a ~0.
% diff = (posFlex - flexConv(end, :));      % ~[-1,1]
% phiCurrent = -log(1 + mean(diff.^2));     % potencial informativo
% 
% % Ganancia adaptativa (con reset por episodio, ya no muere globalmente)
% shapingGain = opts.baseShapingGain * exp(-0.0002 * stepCount);
% 
% % Término shaping (PBRS)
% shapingTerm = shapingGain * (opts.gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% % Reward shaping + Clipping dinámico
% rewardRaw = baseReward + shapingTerm + progressTerm;
% reward = opts.clipLimit * tanh(rewardRaw / opts.clipLimit);
% 
% % ================= DEBUG BLOCK =================
% if this.c == 1
%     fprintf("---- NEW EP ----\n");
% end
% 
% if mod(this.c,10)==0
%     fprintf("c=%d base=%.3f shape=%.3f raw=%.3f final=%.3f | meanDist=%.3f | minDist=%.3f\n", ...
%     this.c, baseReward, shapingTerm, rewardRaw, reward, meanDist, min(distance));
% 
% end
% % ===============================================
% 
% end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%% VERSION 7 v5 + v6 (PBRS + clipping + Huber loss)  %%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% %function [reward, rewardVector, action] = legacy_distanceRewarding_v7(this, action, ~)
% % ===========================
% % Reward v7: Hybrid v5 (signal) + v6 (low variance via Huber)
% % ===========================
% 
% persistent previousPosFlex inactiveSteps previousPhi stepCount
% persistent prevErrHuber
% 
% % Init (first time)
% if isempty(prevErrHuber), prevErrHuber = 0; end
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% if isempty(stepCount), stepCount = 0; end
% 
% % ---- RESET por episodio
% if this.c == 1
%     previousPosFlex = zeros(size(action));
%     inactiveSteps = 0;
%     previousPhi = 0;
%     stepCount = 0;
%     prevErrHuber = NaN;  % para no castigar primer step
% end
% 
% stepCount = stepCount + 1;
% 
% % ---------------------------
% % Parámetros (ajustables)
% % ---------------------------
% opts.gamma = 0.99;
% 
% % Señales principales
% kDist   = 1.0;     % penalización por distancia (suave)
% kProg   = 40;      % ganancia de progreso (v5)
% kShape  = 12;      % ganancia PBRS (más suave que v5 base=20)
% clipLimit = 20;    % clipping tanh
% 
% % Huber
% deltaHuber = 0.05; % umbral Huber (en espacio [0,1]) -> 0.03..0.08 típico
% 
% % Bonuses
% thrPrec = 0.03;
% thrStd  = 0.01;
% precisionBonus = 3;
% stabilityBonus = 2;
% successBonus   = 50;
% 
% % Reward por motor (v5 base)
% rewards = struct( ...
%     'dirInverse', -3, ...
%     'wrongStop', -6, ...
%     'goodMove', 15, ...
%     'goodMove2', 2, ...
%     'inactivityPenalty', -2, ...
%     'moveIncentive', 4, ...
%     'smoothnessPenalty', -2, ...
%     'efficiencyBonus', 3 ...
% );
% 
% rewardVector = zeros(1, length(action));
% 
% % ---------------------------
% % Estado actual (referencia y prótesis)
% % ---------------------------
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% 
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% % ---------------------------
% % Recompensas por motor (dirección + suavidad + eficiencia)
% % ---------------------------
% for i = 1:length(action)
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
% 
%     if abs(slope) > 0.01 && abs(slope) < 0.4
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% previousPosFlex = posFlex;
% 
% % ---------------------------
% % Inactividad (v5)
% % ---------------------------
% distance = abs(posFlex - flexConv(end, :));
% 
% if all(action == 0) && any(distance > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     penalty = rewards.inactivityPenalty * inactiveSteps;
%     rewardVector = rewardVector + penalty;
% else
%     inactiveSteps = 0;
% end
% 
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% % ---------------------------
% % Error robusto (Huber) (v6 style)
% % ---------------------------
% diff = (posFlex - flexConv(end, :));  % [-1,1]
% absDiff = abs(diff);
% 
% huberPerMotor = zeros(1,4);
% for i=1:4
%     if absDiff(i) <= deltaHuber
%         huberPerMotor(i) = 0.5 * (diff(i)^2);
%     else
%         huberPerMotor(i) = deltaHuber * (absDiff(i) - 0.5*deltaHuber);
%     end
% end
% errHuber = mean(huberPerMotor);  % escalar robusto
% 
% % Guardar métricas (para tus logs del env)
% this.meanDistStep = mean(distance);     % útil para comparar con lo anterior
% this.mseStep      = mean(diff.^2);
% this.successStep  = all(distance < thrPrec);
% 
% % ---------------------------
% % Penalización base por distancia (suave)
% % ---------------------------
% rewardVector = rewardVector - kDist * sqrt(distance);
% 
% % ---------------------------
% % Bonuses (v5)
% % ---------------------------
% precisionMask = distance < thrPrec;
% rewardVector(precisionMask) = rewardVector(precisionMask) + precisionBonus;
% 
% if std(distance) < thrStd
%     rewardVector = rewardVector + stabilityBonus;
% end
% 
% baseReward = sum(rewardVector);
% 
% if all(distance < thrPrec)
%     baseReward = baseReward + successBonus;
% end
% 
% % ---------------------------
% % Progreso (v5) pero con errHuber (v6)
% % ---------------------------
% if isnan(prevErrHuber)
%     progressTerm = 0;
% else
%     progressTerm = kProg * (prevErrHuber - errHuber);
% end
% prevErrHuber = errHuber;
% 
% % Clamp del progreso para bajar varianza
% progressTerm = max(min(progressTerm, 5), -5);
% 
% % ---------------------------
% % PBRS (v5) con potencial robusto
% % ---------------------------
% phiCurrent = -log(1 + errHuber);
% 
% % Decaimiento suave de shaping (opcional)
% shapingGain = kShape * exp(-0.0002 * stepCount);
% 
% shapingTerm = shapingGain * (opts.gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% % ---------------------------
% % Reward final + clipping (v5)
% % ---------------------------
% rewardRaw = baseReward + progressTerm + shapingTerm;
% reward = clipLimit * tanh(rewardRaw / clipLimit);
% 
% % Debug cada 10 steps
% if mod(this.c,10)==0
%     fprintf("c=%d base=%.3f prog=%.3f shape=%.3f raw=%.3f final=%.3f | errHuber=%.4f | meanDist=%.4f\n", ...
%         this.c, baseReward, progressTerm, shapingTerm, rewardRaw, reward, errHuber, mean(distance));
% end
% 
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%VERSION 8 (PBRS con Huber loss + clipping mas grande + se baja el base reward y se aumenta el progressTerm)  %%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%function [reward, rewardVector, action] = legacy_distanceRewarding_v8(this, action, ~)
% ===========================
% Reward v8: Tracking-dominant (Progress + PBRS) + Low-variance (Huber)
% ===========================

% persistent previousPosFlex inactiveSteps previousPhi stepCount
% persistent prevErrHuber
% 
% % Init (first time)
% if isempty(prevErrHuber), prevErrHuber = 0; end
% if isempty(previousPosFlex), previousPosFlex = zeros(size(action)); end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% if isempty(previousPhi), previousPhi = 0; end
% if isempty(stepCount), stepCount = 0; end
% 
% % ---- RESET por episodio
% if this.c == 1
%     previousPosFlex = zeros(size(action));
%     inactiveSteps = 0;
%     previousPhi = 0;
%     stepCount = 0;
%     prevErrHuber = NaN;  % no castigar primer step
% end
% 
% stepCount = stepCount + 1;
% 
% % ---------------------------
% % Parámetros (v8)
% % ---------------------------
% gamma = 0.99;
% 
% % Pesos globales (CLAVE)
% wBase = 0.25;      % << reduce dominio del baseReward (0.2..0.35)
% kProg = 120;       % << progreso manda (80..160)
% kShape = 30;       % << PBRS más fuerte (20..40)
% clipLimit = 25;    % clipping un poco más alto
% 
% % Huber (robusto)
% deltaHuber = 0.05;
% 
% % Penalización distancia base
% kDist = 0.7;       % reduce presión por distancia directa (0.5..1.0)
% 
% % Bonus/umbrales
% thrPrec = 0.03;
% thrStd  = 0.01;
% precisionBonus = 2;     % baja un poco para no dominar
% stabilityBonus = 1.5;
% successBonus   = 40;
% 
% % Anti-cheating cuando empeora
% badProgressPenalty = 3;  % penaliza si dErr<0 (2..6)
% 
% % Reward por motor (menos agresivo que v5)
% rewards = struct( ...
%     'dirInverse', -2, ...
%     'wrongStop', -4, ...
%     'goodMove', 8, ...
%     'goodMove2', 1, ...
%     'inactivityPenalty', -1.5, ...
%     'moveIncentive', 2, ...
%     'smoothnessPenalty', -1.5, ...
%     'efficiencyBonus', 2 ...
% );
% 
% rewardVector = zeros(1, length(action));
% 
% % ---------------------------
% % Estado actual (referencia y prótesis)
% % ---------------------------
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% 
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% distance = abs(posFlex - flexConv(end, :));
% diff = (posFlex - flexConv(end, :));
% 
% % ---------------------------
% % Recompensas por motor (dirección + suavidad + eficiencia)
% % ---------------------------
% for i = 1:length(action)
%     if posFlex(i) < flexConv(end, i)
%         correctAction = 1;
%     elseif posFlex(i) > flexConv(end, i)
%         correctAction = -1;
%     else
%         correctAction = 0;
%     end
% 
%     if action(i) == correctAction
%         rewardVector(i) = rewards.goodMove * (action(i) ~= 0) + rewards.goodMove2 * (action(i) == 0);
%     elseif action(i) == 0
%         rewardVector(i) = rewards.wrongStop;
%     else
%         rewardVector(i) = rewards.dirInverse;
%     end
% 
%     slope = posFlex(i) - previousPosFlex(i);
%     rewardVector(i) = rewardVector(i) + rewards.smoothnessPenalty * sqrt(abs(slope));
% 
%     if abs(slope) > 0.01 && abs(slope) < 0.4
%         rewardVector(i) = rewardVector(i) + rewards.efficiencyBonus;
%     end
% end
% previousPosFlex = posFlex;
% 
% % ---------------------------
% % Inactividad (suave)
% % ---------------------------
% if all(action == 0) && any(distance > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     rewardVector = rewardVector + rewards.inactivityPenalty * inactiveSteps;
% else
%     inactiveSteps = 0;
% end
% 
% if any(action ~= 0)
%     rewardVector = rewardVector + rewards.moveIncentive;
% end
% 
% % ---------------------------
% % Error robusto Huber (tracking core)
% % ---------------------------
% absDiff = abs(diff);
% huberPerMotor = zeros(1,4);
% for i=1:4
%     if absDiff(i) <= deltaHuber
%         huberPerMotor(i) = 0.5 * (diff(i)^2);
%     else
%         huberPerMotor(i) = deltaHuber * (absDiff(i) - 0.5*deltaHuber);
%     end
% end
% errHuber = mean(huberPerMotor);
% 
% % Guardar métricas del env (si ya tienes esas properties públicas)
% this.meanDistStep = mean(distance);
% this.mseStep      = mean(diff.^2);
% this.successStep  = all(distance < thrPrec);
% 
% % ---------------------------
% % Penalización por distancia (suave)
% % ---------------------------
% rewardVector = rewardVector - kDist * sqrt(distance);
% 
% % ---------------------------
% % Bonuses (pequeños)
% % ---------------------------
% precisionMask = distance < thrPrec;
% rewardVector(precisionMask) = rewardVector(precisionMask) + precisionBonus;
% 
% if std(distance) < thrStd
%     rewardVector = rewardVector + stabilityBonus;
% end
% 
% baseReward = sum(rewardVector);
% 
% if all(distance < thrPrec)
%     baseReward = baseReward + successBonus;
% end
% 
% % <<<<<< CLAVE: baseReward reducido
% baseReward = wBase * baseReward;
% 
% % ---------------------------
% % Progreso (manda)
% % ---------------------------
% if isnan(prevErrHuber)
%     dErr = 0;
%     progressTerm = 0;
% else
%     dErr = (prevErrHuber - errHuber);   % positivo=mejora
%     progressTerm = kProg * dErr;
% end
% prevErrHuber = errHuber;
% 
% % clamp más grande (para que sí pese)
% progressTerm = max(min(progressTerm, 10), -10);
% 
% % penaliza explícitamente cuando empeora
% if dErr < 0
%     progressTerm = progressTerm - badProgressPenalty;
% end
% 
% % ---------------------------
% % PBRS (fuerte)
% % ---------------------------
% phiCurrent = -log(1 + errHuber);
% 
% % decaimiento suave para no dominar al final
% shapingGain = kShape * exp(-0.00015 * stepCount);
% 
% shapingTerm = shapingGain * (gamma * phiCurrent - previousPhi);
% previousPhi = phiCurrent;
% 
% % ---------------------------
% % Reward final + clipping
% % ---------------------------
% rewardRaw = baseReward + progressTerm + shapingTerm;
% reward = clipLimit * tanh(rewardRaw / clipLimit);
% 
% % Debug cada 10 steps
% if mod(this.c,10)==0
%     fprintf("c=%d base=%.2f prog=%.2f shape=%.2f raw=%.2f final=%.2f | errH=%.4f dErr=%.4f meanDist=%.4f\n", ...
%         this.c, baseReward, progressTerm, shapingTerm, rewardRaw, reward, errHuber, dErr, mean(distance));
% end
% 
% end
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%% VERSION 9 (diatancia absoluta y dErr)  %%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %    function [reward, rewardVector, action] = reward_v9_progressOnly(this, action, ~)
% % ==========================================================
% % Reward V9 (firma compatible):
% % Reward basado en PROGRESO: dErr = err(t-1) - err(t)
% %
% % IMPORTANTE:
% % - NO escribe this.meanDistStep / this.mseStep / this.successStep
% %   (eso debe hacerse en step.m).
% % - Esta función es ROBUSTA si flexConverted/adjustEnc aún están vacíos.
% % ==========================================================
% 
% persistent prevErr inactiveSteps
% 
% if isempty(prevErr), prevErr = NaN; end
% if isempty(inactiveSteps), inactiveSteps = 0; end
% 
% % Reset por episodio
% if this.c == 1
%     prevErr = NaN;
%     inactiveSteps = 0;
% end
% 
% % -----------------------------
% % Obtener q_ref y q de forma segura
% % -----------------------------
% % q_ref (referencia)
% if isempty(this.flexConverted) || size(this.flexConverted,1) < 1
%     q_ref = zeros(1,4);
% else
%     q_ref = this.flexConverted(end, :);
% end
% 
% % q (estado actual)
% if isempty(this.adjustEnc) || size(this.adjustEnc,1) < 1
%     q = zeros(1,4);
% else
%     q = this.adjustEnc(end, :);
% end
% 
% % -----------------------------
% % Error y progreso
% % -----------------------------
% absErrVec = abs(q - q_ref);
% err = mean(absErrVec);
% 
% % dErr: positivo es bueno (error disminuyó)
% if isnan(prevErr)
%     dErr = 0;                 % no castigar primer step
% else
%     dErr = prevErr - err;
% end
% prevErr = err;
% 
% % -----------------------------
% % Hiperparámetros (ajustables)
% % -----------------------------
% kProgress    = 80;     % 40..120
% kInactivity  = 1.5;
% thrSuccess   = 0.03;
% successBonus = 10;
% clipLimit    = 10;
% 
% % -----------------------------
% % Penalización por inactividad
% % -----------------------------
% if all(action == 0) && any(absErrVec > 0.05)
%     inactiveSteps = inactiveSteps + 1;
%     inactivityPenalty = kInactivity * inactiveSteps;
% else
%     inactiveSteps = 0;
%     inactivityPenalty = 0;
% end
% 
% % -----------------------------
% % Bonus por éxito
% % -----------------------------
% successStep = all(absErrVec < thrSuccess);
% bonus = successBonus * double(successStep);
% 
% % -----------------------------
% % Reward final
% % -----------------------------
% rewardRaw = kProgress * dErr + bonus - inactivityPenalty;
% reward    = clipLimit * tanh(rewardRaw / clipLimit);
% 
% % rewardVector (compatible 1x4)
% rewardVector = ones(1, numel(action)) * reward;
% 
% end

% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%% VERSION 10 %%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, action] = reward_v10_lyapunov_window(this, action, ~)
% % ==========================================================
% % Reward V10: Lyapunov progress + Moving Window smoothing
% % - Objetivo: alinear reward con Mean|q - qref| y MSE
% % - r_prog = k * (V_prev - V_curr), V = e^2
% % - e = mean(abs(q - qref))
% % ==========================================================
% 
% persistent prevV prevE stepCount
% persistent inactiveSteps prevPosFlex
% persistent errWindow
% 
% % -------------------------
% % Reset por episodio
% % -------------------------
% if isempty(stepCount); stepCount = 0; end
% if this.c == 1
%     stepCount = 0;
%     prevV = NaN;
%     prevE = NaN;
% 
%     inactiveSteps = 0;
%     prevPosFlex = zeros(size(action));
% 
%     % ventana de error (moving window)
%     W = 10;  % ventana (5..20 recomendado)
%     errWindow = NaN(1, W);
% end
% 
% stepCount = stepCount + 1;
% 
% % -------------------------
% % Parámetros principales
% % -------------------------
% opts.gamma = 0.99;
% 
% % Pesos (ajustables)
% kProgress   = 200;   % escala del progreso Lyapunov (50..400)
% kErrorAbs   = 5;     % penalización base por error medio (1..10)
% kSmooth     = 2;     % penalización por cambio brusco (0.5..5)
% kInactive   = 1.0;   % penalización por inactividad acumulada
% kMoveBonus  = 0.5;   % pequeño bonus por moverse
% successBonus = 20;   % bonus si llega cerca (10..80)
% 
% % Umbrales
% epsNear = 0.03;      % “cerca” por motor
% epsFar  = 0.06;      % “lejos” para inactividad
% 
% % Clipping
% clipLimit = 20;
% 
% rewardVector = zeros(1, numel(action));
% 
% % -------------------------
% % Obtener referencia y estado actual
% % -------------------------
% if this.c == 1
%     flexConv = this.flexJoined_scaler(reduceFlexDimension(this.flexData));
% else
%     flexConv = this.flexConvertedLog{this.c - 1};
% end
% 
% pos = this.motorData(end, :);
% posFlex = this.flexJoined_scaler(encoder2Flex(pos));
% 
% % Error por motor y global
% err = abs(posFlex - flexConv(end, :));      % vector error motor
% e = mean(err);                               % error global mean(|q-qref|)
% mse = mean((posFlex - flexConv(end, :)).^2); % MSE global
% 
% % Guardar métricas para logs (esto lo lee step.m)
% this.meanDistStep = e;
% this.mseStep = mse;
% 
% % Success step: "éxito" si todos los motores están cerca
% this.successStep = all(err < epsNear);
% 
% % -------------------------
% % Ventana deslizante (suavizado del error)
% % -------------------------
% errWindow = [errWindow(2:end), e];
% eWin = mean(errWindow, 'omitnan');  % error suavizado por ventana
% V = eWin^2;                         % energía Lyapunov basada en ventana
% 
% % -------------------------
% % 1) Reward de progreso Lyapunov
% % -------------------------
% if isnan(prevV)
%     r_prog = 0;  % no castigar primer step
% else
%     r_prog = kProgress * (prevV - V);
% end
% prevV = V;
% 
% % -------------------------
% % 2) Penalización por error absoluto
% % -------------------------
% r_err = -kErrorAbs * eWin;
% 
% % -------------------------
% % 3) Penalización por suavidad / cambios bruscos
% % -------------------------
% delta = posFlex - prevPosFlex;
% r_smooth = -kSmooth * mean(abs(delta));
% prevPosFlex = posFlex;
% 
% % -------------------------
% % 4) Penalización por inactividad cuando está lejos
% % -------------------------
% if all(action == 0) && any(err > epsFar)
%     inactiveSteps = inactiveSteps + 1;
% else
%     inactiveSteps = 0;
% end
% r_inactive = -kInactive * inactiveSteps;
% 
% % -------------------------
% % 5) Bonus por moverse (muy pequeño)
% % -------------------------
% r_move = kMoveBonus * any(action ~= 0);
% 
% % -------------------------
% % 6) Bonus por éxito
% % -------------------------
% r_success = 0;
% if all(err < epsNear)
%     r_success = successBonus;
% end
% 
% % -------------------------
% % Reward final
% % -------------------------
% rewardRaw = r_prog + r_err + r_smooth + r_inactive + r_move + r_success;
% 
% % Clipping suave
% reward = clipLimit * tanh(rewardRaw / clipLimit);
% 
% % rewardVector por motor (opcional para debug)
% rewardVector(:) = reward / numel(action);
% 
% % Debug opcional
% % if mod(this.c, 10)==0
% %     fprintf("c=%d eWin=%.4f V=%.4f r_prog=%.3f raw=%.3f final=%.3f\n", ...
% %         this.c, eWin, V, r_prog, rewardRaw, reward);
% % end
% 
% end
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%



% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % %%%%%%%%%%%%%%%% VERSION 12  (Wen 2019, Borkowska 2022, etc.)%%%%%%%%%%%%%
% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, actionOut] = progress_shaping_reward_v1(this, action, ~)
% 
% persistent prevMeanDist previousAction successCounter
% 
% % Acción de salida por defecto
% actionOut = action;
% 
% % Inicialización
% if isempty(prevMeanDist),  prevMeanDist = NaN; end
% if isempty(previousAction), previousAction = zeros(size(action)); end
% if isempty(successCounter), successCounter = 0; end
% 
% % Reset por episodio
% if this.c <= 1
%     prevMeanDist = NaN;
%     previousAction = zeros(size(action));
%     successCounter = 0;
% end
% 
% %% ===== 1) Variables reales del entorno =====
% q     = this.adjustEnc(end,:);       % encoder normalizado
% q_ref = this.flexConverted(end,:);   % referencia glove normalizada
% 
% e = q - q_ref;
% e_t = mean(abs(e));                  % error medio absoluto actual
% 
% if isnan(prevMeanDist)
%     delta_e = 0;
% else
%     delta_e = prevMeanDist - e_t;    % >0 mejora
% end
% 
% %% ===== 2) Hiperparámetros =====
% Kp = 40;     % progreso MUCHO más fuerte
% Kg = 0.3;    % meta más débil
% Ke = 0.02;   % menos castigo por esfuerzo
% Kj = 0.02;   % menos castigo por jerk
% Kd = 2.0;
% 
% successThreshold = 0.10;   % más relajado que el de métricas
% holdSteps = 3;             % pasos consecutivos en éxito
% successBonus = 30;
% holdBonus = 15;
% 
% %% ===== 3) Términos de reward =====
% 
% % (a) progreso: bajar el error
% r_progress = Kp * delta_e;
% 
% % (b) cercanía a la meta
% r_goal = -Kg * e_t;
% 
% % (c) castigo si empeora claramente
% if delta_e < -0.01
%     r_diverge = Kd * abs(delta_e);
% else
%     r_diverge = 0;
% end
% 
% % (d) castigo por esfuerzo de control
% r_effort = Ke * mean(abs(action));
% 
% % (e) castigo por cambios bruscos de acción
% r_jerk = Kj * mean(abs(action - previousAction));
% 
% % (f) bono por éxito
% if all(abs(e) < successThreshold)
%     successCounter = successCounter + 1;
%     r_success = successBonus;
% else
%     successCounter = 0;
%     r_success = 0;
% end
% 
% if successCounter >= holdSteps
%     r_success = r_success + holdBonus;
% end
% 
% %% ===== 4) Reward final =====
% reward = r_progress + r_goal + r_success - r_diverge - r_effort - r_jerk;
% 
% % clipping para estabilizar DQN
% reward = max(min(reward, 25), -25);
% 
% %% ===== 5) Reward vector (solo informativo) =====
% rewardVector = [ ...
%     r_progress, ...
%     r_goal, ...
%     r_success, ...
%    -r_diverge, ...
%    -r_effort, ...
%    -r_jerk];
% 
% %% ===== 5.1) Debug de componentes =====
% if mod(this.c,5) == 0 || this.c == 1
%     fprintf(['[RW DBG] step=%d | progress=% .4f | goal=% .4f | success=% .4f | ' ...
%              'divergence=% .4f | effort=% .4f | jerk=% .4f | total=% .4f\n'], ...
%              this.c, r_progress, r_goal, r_success, -r_diverge, -r_effort, -r_jerk, reward);
% end
% %% ===== 6) Actualizar memoria =====
% prevMeanDist = e_t;
% previousAction = action;
% 
% end



% % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % %%%%%%%%%%%%%%%% VERSION 13  (Wen 2019, Borkowska 2022, etc.) optimizado %%%%%%%%%%%%%%
% % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% function [reward, rewardVector, actionOut] = legacy_distanceRewarding(this, action, ~)
% 
% persistent prevMeanDist previousAction successCounter
% 
% actionOut = action;
% 
% if isempty(prevMeanDist), prevMeanDist = NaN; end
% if isempty(previousAction), previousAction = zeros(size(action)); end
% if isempty(successCounter), successCounter = 0; end
% 
% if this.c <= 1
%     prevMeanDist = NaN;
%     previousAction = zeros(size(action));
%     successCounter = 0;
% end
% 
% %% Variables reales del entorno
% q     = this.adjustEnc(end,:);
% q_ref = this.flexConverted(end,:);
% 
% e = q - q_ref;
% e_t = mean(abs(e));
% 
% if isnan(prevMeanDist)
%     delta_e = 0;
% else
%     delta_e = prevMeanDist - e_t;
% end
% 
% %% Hiperparámetros reescalados
% Kp = 40;      % progreso fuerte
% Kg = 0.25;    % castigo por distancia mucho menor
% Ke = 0.02;    % menor castigo por esfuerzo
% Kj = 0.02;    % menor castigo por jerk
% Kd = 0.0;     % divergencia desactivada temporalmente
% 
% successThreshold = 0.10;
% holdSteps = 3;
% successBonus = 30;
% holdBonus = 15;
% 
% %% Términos
% r_progress = Kp * delta_e;
% r_goal     = -Kg * e_t;
% 
% r_diverge = 0;
% r_effort  = Ke * mean(abs(action));
% r_jerk    = Kj * mean(abs(action - previousAction));
% 
% if all(abs(e) < successThreshold)
%     successCounter = successCounter + 1;
%     r_success = successBonus;
% else
%     successCounter = 0;
%     r_success = 0;
% end
% 
% if successCounter >= holdSteps
%     r_success = r_success + holdBonus;
% end
% 
% %% Reward total
% reward = r_progress + r_goal + r_success - r_diverge - r_effort - r_jerk;
% reward = max(min(reward, 25), -25);
% 
% %% Vector informativo
% rewardVector = [ ...
%     r_progress, ...
%     r_goal, ...
%     r_success, ...
%    -r_diverge, ...
%    -r_effort, ...
%    -r_jerk];
% 
% %% Debug
% if mod(this.c,5) == 0 || this.c == 1
%     fprintf(['[RW DBG V2] step=%d | progress=% .4f | goal=% .4f | success=% .4f | ' ...
%              'divergence=% .4f | effort=% .4f | jerk=% .4f | total=% .4f\n'], ...
%              this.c, r_progress, r_goal, r_success, -r_diverge, -r_effort, -r_jerk, reward);
% end
% 
% prevMeanDist = e_t;
% previousAction = action;
% 
% end



% % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % %%%%%%%%%%%%%%%% VERSION 14 REWARD SIMPLE ERR_PREV - ERR_ACT %%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     %function [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
% 
%     % ============================================================
%     % SIMPLE PROGRESS REWARD (diagnostic version)
%     % reward = previous error norm - current error norm
%     % Positive reward if error decreases
%     % ============================================================
% 
%     persistent prevErrNorm
% 
%     % -------- reset por episodio --------
%     if this.c == 1
%         prevErrNorm = NaN;
%     end
% 
%     % -------- estado actual --------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     err = q - q_ref;
% 
%     currErrNorm = norm(err);
% 
%     % -------- reward --------
%     if isnan(prevErrNorm)
%         reward = 0;
%     else
%         reward = prevErrNorm - currErrNorm;
%     end
% 
%     % guardar error para siguiente step
%     prevErrNorm = currErrNorm;
% 
%     % -------- rewardVector compatible con pipeline --------
%     rewardVector = reward * ones(1,length(action));
% 
%     % -------- debug opcional --------
%     if mod(this.c,5) == 1 || this.c == 1
%         fprintf('[RW SIMPLE] step=%d | errNorm=%.4f | reward=%.4f\n', ...
%             this.c, currErrNorm, reward);
%     end
% 
%     end
% 
% % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%



% % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % %%%%%%%%%%%%%%%% VERSION 15 REWARD SIMPLE ERR_PREV - ERR_ACT + BONUS %%%%%%%%%%%%%%%%
% % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
% % ============================================================
% % Reward simple + terminal bonus
% % ------------------------------------------------------------
% % 1) Reward principal: progreso en reducción del error
% %       reward = prevErrNorm - currErrNorm
% %
% % 2) Bonus por "near success"
% % 3) Bonus mayor por "strict success"
% %
% % Compatible con pipeline:
% %   function [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
% % ============================================================
% 
%     persistent prevErrNorm prevNearFlag prevSuccessFlag
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(prevErrNorm)
%         prevErrNorm    = NaN;
%         prevNearFlag   = false;
%         prevSuccessFlag = false;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);      % estado actual de prótesis
%     q_ref = this.flexConverted(end,:);  % referencia
%     err   = q - q_ref;
%     absErr = abs(err);
% 
%     currErrNorm = norm(err);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;   % mismo criterio estricto que estás usando en step
%     thrNear    = 0.30;   % zona intermedia más permisiva
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Reward por progreso
%     % --------------------------------------------------------
%     if isnan(prevErrNorm)
%         progressReward = 0;
%     else
%         progressReward = prevErrNorm - currErrNorm;
%     end
% 
%     % --------------------------------------------------------
%     % 2) Bonus terminal / por región objetivo
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     % Bonus solo cuando entra por primera vez a la región
%     if isNear && ~prevNearFlag
%         nearBonus = 0.5;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = 2.0;
%     end
% 
%     % Bonus de mantenimiento suave si ya está dentro
%     if isSuccess
%         successBonus = successBonus + 0.2;
%     elseif isNear
%         nearBonus = nearBonus + 0.05;
%     end
% 
%     % --------------------------------------------------------
%     % Reward total
%     % --------------------------------------------------------
%     reward = progressReward + nearBonus + successBonus;
% 
%     % --------------------------------------------------------
%     % Vector de reward compatible con tu pipeline
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria para siguiente step
%     % --------------------------------------------------------
%     prevErrNorm     = currErrNorm;
%     prevNearFlag    = isNear;
%     prevSuccessFlag = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW SIMPLE+BONUS] step=%d | errNorm=%.4f | progress=%.4f | ' ...
%                  'near=%d | success=%d | nearBonus=%.2f | successBonus=%.2f | total=%.4f\n'], ...
%                  this.c, currErrNorm, progressReward, ...
%                  isNear, isSuccess, nearBonus, successBonus, reward);
%     end
% end
% % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%






% % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % %%%%%%%%%%%%%%%% VERSION 16 REWARD SIMPLE ERR_PREV - ERR_ACT + BONUS + INACTIVITY PENALTY %%%%%%%%%%%%%%%%
% % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
% % ============================================================
% % Reward with:
% % 1) global progress
% % 2) motor-wise progress shaping
% % 3) near-success bonus
% % 4) success bonus
% % Compatible with:
% %   function [reward, rewardVector, action] = legacy_distanceRewarding(this, action)
% % ============================================================
% 
%     persistent prevErrNorm prevAbsErr prevNearFlag prevSuccessFlag
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(prevErrNorm)
%         prevErrNorm     = NaN;
%         prevAbsErr      = NaN(1,4);
%         prevNearFlag    = false;
%         prevSuccessFlag = false;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
%     err   = q - q_ref;
%     absErr = abs(err);
% 
%     currErrNorm = norm(err);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Progreso global
%     % --------------------------------------------------------
%     if isnan(prevErrNorm)
%         globalProgress = 0;
%     else
%         globalProgress = prevErrNorm - currErrNorm;
%     end
% 
%     % --------------------------------------------------------
%     % 2) Progreso por motor
%     %    positivo si baja |error_i|
%     % --------------------------------------------------------
%     if any(isnan(prevAbsErr))
%         motorProgress = 0;
%     else
%         motorDelta = prevAbsErr - absErr;   % 1x4
%         motorProgress = mean(motorDelta);
%     end
% 
%     % --------------------------------------------------------
%     % 3) Bonos terminales
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = 0.75;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = 3.0;
%     end
% 
%     % mantenimiento suave dentro de la región
%     if isSuccess
%         successBonus = successBonus + 0.20;
%     elseif isNear
%         nearBonus = nearBonus + 0.05;
%     end
% 
%     % --------------------------------------------------------
%     % 4) Penalización muy leve por inacción total
%     %    solo si la acción es cero en todos los motores
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.02;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Reward total
%     % pesos:
%     % - globalProgress: guía general
%     % - motorProgress: refinamiento por dedo
%     % --------------------------------------------------------
%     reward = ...
%         0.7 * globalProgress + ...
%         0.3 * motorProgress + ...
%         nearBonus + ...
%         successBonus + ...
%         inactivityPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     prevErrNorm     = currErrNorm;
%     prevAbsErr      = absErr;
%     prevNearFlag    = isNear;
%     prevSuccessFlag = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW MOTOR-SHAPING] step=%d | errNorm=%.4f | gProg=%.4f | ' ...
%                  'mProg=%.4f | near=%d | success=%d | nB=%.2f | sB=%.2f | total=%.4f\n'], ...
%                  this.c, currErrNorm, globalProgress, motorProgress, ...
%                  isNear, isSuccess, nearBonus, successBonus, reward);
%     end
% end





% % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % %%%%%%%%%%%%%%%% VERSION 17 REWARD ES VERSION 16 CON MEJORAS PARA QUE SE MANTENGA EN LA ZONA DE EXITO %%%%%%%%%%%%%%%%
% % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, action] = motor_shaping_reward_v2(this, action)
% % ============================================================
% % Reward v2:
% % - progreso global
% % - progreso por motor
% % - bonus fuerte por near/success
% % - bonus por permanencia en success
% % - penalización por salir de near/success
% % ============================================================
% 
%     persistent prevErrNorm prevAbsErr prevNearFlag prevSuccessFlag
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(prevErrNorm)
%         prevErrNorm     = NaN;
%         prevAbsErr      = NaN(1,4);
%         prevNearFlag    = false;
%         prevSuccessFlag = false;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
%     err   = q - q_ref;
%     absErr = abs(err);
% 
%     currErrNorm = norm(err);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Progreso global
%     % --------------------------------------------------------
%     if isnan(prevErrNorm)
%         globalProgress = 0;
%     else
%         globalProgress = prevErrNorm - currErrNorm;
%     end
% 
%     % --------------------------------------------------------
%     % 2) Progreso por motor
%     % --------------------------------------------------------
%     if any(isnan(prevAbsErr))
%         motorProgress = 0;
%     else
%         motorDelta = prevAbsErr - absErr;   % 1x4
%         motorProgress = mean(motorDelta);
%     end
% 
%     % --------------------------------------------------------
%     % 3) Bonos por regiones
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     % Bonus de entrada a zona near
%     if isNear && ~prevNearFlag
%         nearBonus = nearBonus + 1.0;
%     end
% 
%     % Bonus de entrada a success
%     if isSuccess && ~prevSuccessFlag
%         successBonus = successBonus + 6.0;
%     end
% 
%     % Bonus de permanencia
%     if isSuccess
%         successBonus = successBonus + 0.50;
%     elseif isNear
%         nearBonus = nearBonus + 0.10;
%     end
% 
%     % --------------------------------------------------------
%     % 4) Penalización por salir de región buena
%     % --------------------------------------------------------
%     leavePenalty = 0;
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = leavePenalty - 0.75;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = leavePenalty - 0.25;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Penalización leve por inacción total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.02;
%     end
% 
%     % --------------------------------------------------------
%     % 6) Penalización muy leve por error final absoluto
%     %    ayuda a empujar el cierre fino
%     % --------------------------------------------------------
%     finalErrorPenalty = -0.05 * mean(absErr);
% 
%     % --------------------------------------------------------
%     % 7) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         0.7 * globalProgress + ...
%         0.3 * motorProgress + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         inactivityPenalty + ...
%         finalErrorPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     prevErrNorm     = currErrNorm;
%     prevAbsErr      = absErr;
%     prevNearFlag    = isNear;
%     prevSuccessFlag = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V2] step=%d | errNorm=%.4f | gProg=%.4f | ' ...
%                  'mProg=%.4f | near=%d | success=%d | nB=%.2f | ' ...
%                  'sB=%.2f | leave=%.2f | finErrPen=%.4f | total=%.4f\n'], ...
%                  this.c, currErrNorm, globalProgress, motorProgress, ...
%                  isNear, isSuccess, nearBonus, successBonus, ...
%                  leavePenalty, finalErrorPenalty, reward);
%     end
% end




% % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % %%%%%%%%%%%%%%%% VERSION 18 REWARD ES VERSION 17 CON MEJORAS PARA QUE SE MANTENGA EN LA ZONA DE EXITO %%%%%%%%%%%%%%%%
% % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% %function [reward, rewardVector, action] = motor_shaping_reward_v2_soft(this, action)
% % ============================================================
% % Reward v2 soft:
% % - progreso global
% % - progreso por motor
% % - bonus moderado por near/success
% % - bonus moderado por permanencia
% % - penalización moderada por salir de regiones buenas
% % ============================================================
% 
%     persistent prevErrNorm prevAbsErr prevNearFlag prevSuccessFlag
% 
%     if this.c == 1 || isempty(prevErrNorm)
%         prevErrNorm     = NaN;
%         prevAbsErr      = NaN(1,4);
%         prevNearFlag    = false;
%         prevSuccessFlag = false;
%     end
% 
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
%     err   = q - q_ref;
%     absErr = abs(err);
% 
%     currErrNorm = norm(err);
% 
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     if isnan(prevErrNorm)
%         globalProgress = 0;
%     else
%         globalProgress = prevErrNorm - currErrNorm;
%     end
% 
%     if any(isnan(prevAbsErr))
%         motorProgress = 0;
%     else
%         motorDelta = prevAbsErr - absErr;
%         motorProgress = mean(motorDelta);
%     end
% 
%     nearBonus = 0;
%     successBonus = 0;
%     leavePenalty = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = nearBonus + 1.0;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = successBonus + 4.5;
%     end
% 
%     if isSuccess
%         successBonus = successBonus + 0.35;
%     elseif isNear
%         nearBonus = nearBonus + 0.10;
%     end
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = leavePenalty - 0.40;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = leavePenalty - 0.15;
%     end
% 
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.02;
%     end
% 
%     finalErrorPenalty = -0.03 * mean(absErr);
% 
%     reward = ...
%         0.7 * globalProgress + ...
%         0.3 * motorProgress + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         inactivityPenalty + ...
%         finalErrorPenalty;
% 
%     rewardVector = reward * ones(1, length(action));
% 
%     prevErrNorm     = currErrNorm;
%     prevAbsErr      = absErr;
%     prevNearFlag    = isNear;
%     prevSuccessFlag = isSuccess;
% 
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V2 SOFT] step=%d | errNorm=%.4f | gProg=%.4f | ' ...
%                  'mProg=%.4f | near=%d | success=%d | nB=%.2f | ' ...
%                  'sB=%.2f | leave=%.2f | finErrPen=%.4f | total=%.4f\n'], ...
%                  this.c, currErrNorm, globalProgress, motorProgress, ...
%                  isNear, isSuccess, nearBonus, successBonus, ...
%                  leavePenalty, finalErrorPenalty, reward);
%     end
% end




% % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 19 REWARD ES VERSION 18 CON MEJORAS PARA QUE SE MANTENGA EN LA ZONA DE EXITO Y PENALIZAVION POR INACTIVIDAD %%%%%%%%%%%%%%%%
% % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % 
% %function [reward, rewardVector, action] = motor_shaping_reward_v3(this, action)
% % ============================================================
% % Reward v3:
% % - Progreso global
% % - Progreso por motor
% % - Penalización por error actual (residual)
% % - Bonus por near/success
% % - Bonus por permanencia en success
% % - Penalización por salir de success/near
% % - Penalización por empeorar el error
% % ============================================================
% 
%     persistent prevErrNorm prevAbsErr prevNearFlag prevSuccessFlag stableSuccessCount
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(prevErrNorm)
%         prevErrNorm       = NaN;
%         prevAbsErr        = NaN(1,4);
%         prevNearFlag      = false;
%         prevSuccessFlag   = false;
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
%     err   = q - q_ref;
%     absErr = abs(err);
% 
%     currErrNorm = norm(err);
%     meanAbsErr  = mean(absErr);
%     mseErr      = mean(err.^2);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Progreso global
%     % --------------------------------------------------------
%     if isnan(prevErrNorm)
%         globalProgress = 0;
%     else
%         globalProgress = prevErrNorm - currErrNorm;
%     end
% 
%     % --------------------------------------------------------
%     % 2) Progreso por motor
%     % --------------------------------------------------------
%     if any(isnan(prevAbsErr))
%         motorProgress = 0;
%         motorWorsening = 0;
%     else
%         motorDelta = prevAbsErr - absErr;      % positivo si mejora
%         motorProgress = mean(motorDelta);
% 
%         % penaliza empeoramiento promedio
%         motorWorsening = mean(max(-motorDelta, 0));
%     end
% 
%     % --------------------------------------------------------
%     % 3) Penalización por error residual actual
%     %    Esta parte apunta directamente a bajar MAD y MSE
%     % --------------------------------------------------------
%     residualPenalty = -0.20 * meanAbsErr - 0.10 * mseErr;
% 
%     % --------------------------------------------------------
%     % 4) Bonos por regiones near / success
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = nearBonus + 1.0;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = successBonus + 5.0;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Premio por permanencia / estabilidad
%     % --------------------------------------------------------
%     if isSuccess
%         stableSuccessCount = stableSuccessCount + 1;
%         successBonus = successBonus + 0.40 + 0.05*min(stableSuccessCount, 10);
%     elseif isNear
%         stableSuccessCount = 0;
%         nearBonus = nearBonus + 0.10;
%     else
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % 6) Penalización por salir de regiones buenas
%     % --------------------------------------------------------
%     leavePenalty = 0;
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = leavePenalty - 0.60;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = leavePenalty - 0.20;
%     end
% 
%     % --------------------------------------------------------
%     % 7) Penalización si el error global empeora
%     % --------------------------------------------------------
%     worsenPenalty = 0;
%     if ~isnan(prevErrNorm) && currErrNorm > prevErrNorm
%         worsenPenalty = -0.15 * (currErrNorm - prevErrNorm);
%     end
% 
%     % --------------------------------------------------------
%     % 8) Penalización leve por inacción total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.02;
%     end
% 
%     % --------------------------------------------------------
%     % 9) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         0.45 * globalProgress + ...
%         0.20 * motorProgress + ...
%         residualPenalty + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         worsenPenalty + ...
%         (-0.10 * motorWorsening) + ...
%         inactivityPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     prevErrNorm       = currErrNorm;
%     prevAbsErr        = absErr;
%     prevNearFlag      = isNear;
%     prevSuccessFlag   = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V3] step=%d | errNorm=%.4f | meanAbsErr=%.4f | mse=%.4f | ' ...
%                  'gProg=%.4f | mProg=%.4f | mWors=%.4f | near=%d | success=%d | ' ...
%                  'nB=%.2f | sB=%.2f | leave=%.2f | worsen=%.4f | resid=%.4f | total=%.4f\n'], ...
%                  this.c, currErrNorm, meanAbsErr, mseErr, ...
%                  globalProgress, motorProgress, motorWorsening, ...
%                  isNear, isSuccess, nearBonus, successBonus, ...
%                  leavePenalty, worsenPenalty, residualPenalty, reward);
%     end
% end




% % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 20 PERDIDA HUBER %%%%%%%%%%%%%%%%
% % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % 
% %function [reward, rewardVector, action] = reward_huber_shaping_v4(this, action)
% % ============================================================
% % Reward v4:
% % - Huber loss sobre error actual
% % - Potential-based shaping
% % - Bonus por near/success
% % - Bonus por permanencia en success
% % - Penalización por salir de success/near
% % - Penalización suave de magnitud de acción
% % ============================================================
% 
%     persistent previousPhi prevNearFlag prevSuccessFlag stableSuccessCount
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(previousPhi)
%         previousPhi       = 0;
%         prevNearFlag      = false;
%         prevSuccessFlag   = false;
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     err   = q - q_ref;
%     absErr = abs(err);
% 
%     meanAbsErr = mean(absErr);
%     mseErr     = mean(err.^2);
%     errNorm    = norm(err);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Huber loss por motor
%     % --------------------------------------------------------
%     delta = 0.10;
% 
%     huberVals = zeros(size(err));
%     for i = 1:length(err)
%         e = abs(err(i));
%         if e <= delta
%             huberVals(i) = 0.5 * e^2;
%         else
%             huberVals(i) = delta * (e - 0.5 * delta);
%         end
%     end
% 
%     huberMean = mean(huberVals);
% 
%     % Reward por error actual (negativa)
%     r_huber = -2.0 * huberMean;
% 
%     % --------------------------------------------------------
%     % 2) Potential-based shaping
%     %    Potencial más alto cuando el error es menor
%     % --------------------------------------------------------
%     phi = -errNorm;
% 
%     if this.c == 1
%         r_shaping = 0;
%     else
%         r_shaping = phi - previousPhi;
%     end
% 
%     % peso shaping
%     r_shaping = 1.0 * r_shaping;
% 
%     % --------------------------------------------------------
%     % 3) Bonus por regiones near / success
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = nearBonus + 0.8;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = successBonus + 3.5;
%     end
% 
%     % --------------------------------------------------------
%     % 4) Premio por permanencia estable
%     % --------------------------------------------------------
%     if isSuccess
%         stableSuccessCount = stableSuccessCount + 1;
%         successBonus = successBonus + 0.25 + 0.03 * min(stableSuccessCount, 10);
%     elseif isNear
%         stableSuccessCount = 0;
%         nearBonus = nearBonus + 0.08;
%     else
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Penalización por salir de regiones buenas
%     % --------------------------------------------------------
%     leavePenalty = 0;
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = leavePenalty - 0.40;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = leavePenalty - 0.15;
%     end
% 
%     % --------------------------------------------------------
%     % 6) Penalización suave por magnitud de acción
%     % --------------------------------------------------------
%     actionPenalty = -0.01 * mean(action.^2);
% 
%     % --------------------------------------------------------
%     % 7) Penalización leve por inacción total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.01;
%     end
% 
%     % --------------------------------------------------------
%     % 8) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         r_huber + ...
%         r_shaping + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         actionPenalty + ...
%         inactivityPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     previousPhi     = phi;
%     prevNearFlag    = isNear;
%     prevSuccessFlag = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V4 HUBER] step=%d | errNorm=%.4f | meanAbsErr=%.4f | mse=%.4f | ' ...
%                  'huber=%.4f | r_huber=%.4f | r_shape=%.4f | near=%d | success=%d | ' ...
%                  'nB=%.2f | sB=%.2f | leave=%.2f | actPen=%.4f | total=%.4f\n'], ...
%                  this.c, errNorm, meanAbsErr, mseErr, ...
%                  huberMean, r_huber, r_shaping, ...
%                  isNear, isSuccess, nearBonus, successBonus, ...
%                  leavePenalty, actionPenalty, reward);
%     end
% end





% % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 21 PERDIDA HUBER + premio por mantenerse en error bajo %%%%%%%%%%%%%%%%
% % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % %
% %function [reward, rewardVector, action] = reward_huber_precision_v5(this, action)
% % ============================================================
% % Reward v5:
% % - Huber loss sobre error actual
% % - Potential-based shaping
% % - Precision boost exponencial
% % - Bonus por near/success
% % - Bonus por permanencia en success
% % - Penalización por salir de success/near
% % - Penalización suave de acción
% % ============================================================
% 
%     persistent previousPhi prevNearFlag prevSuccessFlag stableSuccessCount
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(previousPhi)
%         previousPhi        = 0;
%         prevNearFlag       = false;
%         prevSuccessFlag    = false;
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     err    = q - q_ref;
%     absErr = abs(err);
% 
%     meanAbsErr = mean(absErr);
%     mseErr     = mean(err.^2);
%     errNorm    = norm(err);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Huber loss por motor
%     % --------------------------------------------------------
%     delta = 0.10;
%     huberVals = zeros(size(err));
% 
%     for i = 1:length(err)
%         e = abs(err(i));
%         if e <= delta
%             huberVals(i) = 0.5 * e^2;
%         else
%             huberVals(i) = delta * (e - 0.5 * delta);
%         end
%     end
% 
%     huberMean = mean(huberVals);
% 
%     % Penalización robusta por error actual
%     r_huber = -1.5 * huberMean;
% 
%     % --------------------------------------------------------
%     % 2) Potential-based shaping
%     % --------------------------------------------------------
%     phi = -errNorm;
% 
%     if this.c == 1
%         r_shaping = 0;
%     else
%         r_shaping = phi - previousPhi;
%     end
% 
%     r_shaping = 0.8 * r_shaping;
% 
%     % --------------------------------------------------------
%     % 3) Precision boost (NUEVO, clave de v5)
%     %    Recompensa suave y creciente cuando el error es pequeño
%     % --------------------------------------------------------
%     precisionBoost = 1.2 * exp(-5.0 * errNorm);
% 
%     % refuerzo extra si ya está muy cerca
%     if errNorm < 0.25
%         precisionBoost = precisionBoost + 0.8 * (0.25 - errNorm);
%     end
% 
%     % --------------------------------------------------------
%     % 4) Bonus por near / success
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = nearBonus + 0.8;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = successBonus + 3.0;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Premio por permanencia estable
%     % --------------------------------------------------------
%     if isSuccess
%         stableSuccessCount = stableSuccessCount + 1;
%         successBonus = successBonus + 0.25 + 0.04 * min(stableSuccessCount, 10);
%     elseif isNear
%         stableSuccessCount = 0;
%         nearBonus = nearBonus + 0.08;
%     else
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % 6) Penalización por salir de regiones buenas
%     % --------------------------------------------------------
%     leavePenalty = 0;
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = leavePenalty - 0.40;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = leavePenalty - 0.15;
%     end
% 
%     % --------------------------------------------------------
%     % 7) Penalización suave por acción
%     % --------------------------------------------------------
%     actionPenalty = -0.01 * mean(action.^2);
% 
%     % --------------------------------------------------------
%     % 8) Penalización leve por inacción total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.01;
%     end
% 
%     % --------------------------------------------------------
%     % 9) Penalización residual explícita
%     %    (para empujar MAD/MSE)
%     % --------------------------------------------------------
%     residualPenalty = -0.10 * meanAbsErr - 0.05 * mseErr;
% 
%     % --------------------------------------------------------
%     % 10) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         r_huber + ...
%         r_shaping + ...
%         precisionBoost + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         actionPenalty + ...
%         inactivityPenalty + ...
%         residualPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     previousPhi     = phi;
%     prevNearFlag    = isNear;
%     prevSuccessFlag = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V5] step=%d | errNorm=%.4f | meanAbsErr=%.4f | mse=%.4f | ' ...
%                  'huber=%.4f | r_huber=%.4f | r_shape=%.4f | prec=%.4f | ' ...
%                  'near=%d | success=%d | nB=%.2f | sB=%.2f | leave=%.2f | ' ...
%                  'actPen=%.4f | resid=%.4f | total=%.4f\n'], ...
%                  this.c, errNorm, meanAbsErr, mseErr, ...
%                  huberMean, r_huber, r_shaping, precisionBoost, ...
%                  isNear, isSuccess, nearBonus, successBonus, ...
%                  leavePenalty, actionPenalty, residualPenalty, reward);
%     end
% end






% % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 22 Huber %%%%%%%%%%%%%%%%
% % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % %
% % %function [reward, rewardVector, action] = reward_huber_precision_v6(this, action)
% % ============================================================
% % Reward v6:
% % - Error actual con Huber
% % - Progreso incremental dominante
% % - Bonus de precision localizado
% % - Penalizacion de magnitud de accion
% % - Penalizacion por cambio brusco de accion
% % - Bonus suaves por near/success
% % ============================================================
% 
%     persistent previousErrNorm prevAction prevNearFlag prevSuccessFlag stableSuccessCount
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(previousErrNorm)
%         previousErrNorm     = [];
%         prevAction          = zeros(size(action));
%         prevNearFlag        = false;
%         prevSuccessFlag     = false;
%         stableSuccessCount  = 0;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     err    = q - q_ref;
%     absErr = abs(err);
% 
%     meanAbsErr = mean(absErr);
%     errNorm    = norm(err);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Penalizacion por error actual (Huber)
%     % --------------------------------------------------------
%     delta = 0.10;
%     huberVals = zeros(size(err));
% 
%     for i = 1:length(err)
%         e = abs(err(i));
%         if e <= delta
%             huberVals(i) = 0.5 * e^2;
%         else
%             huberVals(i) = delta * (e - 0.5 * delta);
%         end
%     end
% 
%     huberMean = mean(huberVals);
% 
%     % Error actual: castigo base
%     r_error = -1.0 * huberMean;
% 
%     % --------------------------------------------------------
%     % 2) Progreso incremental (termino principal)
%     % --------------------------------------------------------
%     if isempty(previousErrNorm) || this.c == 1
%         deltaErr = 0;
%     else
%         deltaErr = previousErrNorm - errNorm;   % positivo si mejora
%     end
% 
%     r_progress = 2.5 * deltaErr;
% 
%     % --------------------------------------------------------
%     % 3) Bonus de precision localizado
%     %    Solo empieza a actuar cuando ya esta relativamente cerca
%     % --------------------------------------------------------
%     precisionBonus = 0;
% 
%     if errNorm < 0.50
%         precisionBonus = 0.4 * (0.50 - errNorm);
%     end
% 
%     if errNorm < 0.25
%         precisionBonus = precisionBonus + 0.8 * (0.25 - errNorm);
%     end
% 
%     if errNorm < 0.10
%         precisionBonus = precisionBonus + 1.2 * (0.10 - errNorm);
%     end
% 
%     % --------------------------------------------------------
%     % 4) Bonus suaves por near / success
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = 0.25;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = 0.80;
%     end
% 
%     if isSuccess
%         stableSuccessCount = stableSuccessCount + 1;
%         successBonus = successBonus + 0.05 * min(stableSuccessCount, 10);
%     else
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Penalizacion por salir de zona buena
%     % --------------------------------------------------------
%     leavePenalty = 0;
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = -0.20;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = -0.08;
%     end
% 
%     % --------------------------------------------------------
%     % 6) Penalizacion por magnitud de accion
%     % --------------------------------------------------------
%     actionPenalty = -0.02 * mean(action.^2);
% 
%     % --------------------------------------------------------
%     % 7) Penalizacion por cambio brusco de accion
%     % --------------------------------------------------------
%     actionChangePenalty = -0.03 * mean((action - prevAction).^2);
% 
%     % --------------------------------------------------------
%     % 8) Penalizacion por inaccion total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.01;
%     end
% 
%     % --------------------------------------------------------
%     % 9) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         r_error + ...
%         r_progress + ...
%         precisionBonus + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         actionPenalty + ...
%         actionChangePenalty + ...
%         inactivityPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     previousErrNorm  = errNorm;
%     prevAction       = action;
%     prevNearFlag     = isNear;
%     prevSuccessFlag  = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V6] step=%d | errNorm=%.4f | meanAbsErr=%.4f | ' ...
%                  'r_error=%.4f | dErr=%.4f | r_prog=%.4f | prec=%.4f | ' ...
%                  'near=%d | success=%d | nB=%.2f | sB=%.2f | leave=%.2f | ' ...
%                  'actPen=%.4f | dActPen=%.4f | total=%.4f\n'], ...
%                  this.c, errNorm, meanAbsErr, ...
%                  r_error, deltaErr, r_progress, precisionBonus, ...
%                  isNear, isSuccess, nearBonus, successBonus, ...
%                  leavePenalty, actionPenalty, actionChangePenalty, reward);
%     end
% end




% % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 23 Huber penalizacion excesiva, afinamiento a V22 %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % %
% % % %function [reward, rewardVector, action] = reward_huber_precision_v6(this, action)
% % ============================================================
% % Reward v6 ajustada para acciones discretas 4D {-1,0,1}
% % - Error actual con Huber
% % - Progreso incremental dominante
% % - Bonus de precision localizado
% % - Penalizacion por accion excesiva
% % - Penalizacion por cambios bruscos
% % - Bonus suaves por near/success
% % ============================================================
% 
%     persistent previousErrNorm prevAction prevNearFlag prevSuccessFlag stableSuccessCount
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(previousErrNorm)
%         previousErrNorm    = [];
%         prevAction         = zeros(size(action));
%         prevNearFlag       = false;
%         prevSuccessFlag    = false;
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     err    = q - q_ref;
%     absErr = abs(err);
%     errNorm = norm(err);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Error actual con Huber
%     % --------------------------------------------------------
%     delta = 0.10;
%     huberVals = zeros(size(err));
% 
%     for i = 1:length(err)
%         e = abs(err(i));
%         if e <= delta
%             huberVals(i) = 0.5 * e^2;
%         else
%             huberVals(i) = delta * (e - 0.5 * delta);
%         end
%     end
% 
%     huberMean = mean(huberVals);
%     r_error = -1.0 * huberMean;
% 
%     % --------------------------------------------------------
%     % 2) Progreso incremental (termino principal)
%     % --------------------------------------------------------
%     if isempty(previousErrNorm) || this.c == 1
%         deltaErr = 0;
%     else
%         deltaErr = previousErrNorm - errNorm;   % positivo si mejora
%     end
% 
%     r_progress = 3.0 * deltaErr;
% 
%     % --------------------------------------------------------
%     % 3) Bonus de precision localizado
%     % --------------------------------------------------------
%     precisionBonus = 0;
% 
%     if errNorm < 0.50
%         precisionBonus = precisionBonus + 0.30 * (0.50 - errNorm);
%     end
% 
%     if errNorm < 0.25
%         precisionBonus = precisionBonus + 0.70 * (0.25 - errNorm);
%     end
% 
%     if errNorm < 0.10
%         precisionBonus = precisionBonus + 1.00 * (0.10 - errNorm);
%     end
% 
%     % --------------------------------------------------------
%     % 4) Bonus suaves por near / success
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = 0.20;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = 0.70;
%     end
% 
%     if isSuccess
%         stableSuccessCount = stableSuccessCount + 1;
%         successBonus = successBonus + 0.04 * min(stableSuccessCount, 10);
%     else
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Penalizacion por salir de region buena
%     % --------------------------------------------------------
%     leavePenalty = 0;
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = -0.20;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = -0.08;
%     end
% 
%     % --------------------------------------------------------
%     % 6) Penalizacion por magnitud de accion
%     %    Castiga usar demasiados motores a la vez
%     % --------------------------------------------------------
%     activeMotors = sum(action ~= 0);
%     actionPenalty = -0.015 * activeMotors;
% 
%     % --------------------------------------------------------
%     % 7) Penalizacion por cambio brusco de accion
%     % --------------------------------------------------------
%     actionChangePenalty = -0.025 * mean((action - prevAction).^2);
% 
%     % --------------------------------------------------------
%     % 8) Penalizacion por inaccion total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.01;
%     end
% 
%     % --------------------------------------------------------
%     % 9) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         r_error + ...
%         r_progress + ...
%         precisionBonus + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         actionPenalty + ...
%         actionChangePenalty + ...
%         inactivityPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     previousErrNorm  = errNorm;
%     prevAction       = action;
%     prevNearFlag     = isNear;
%     prevSuccessFlag  = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V6] step=%d | errNorm=%.4f | r_err=%.4f | dErr=%.4f | ' ...
%                  'r_prog=%.4f | prec=%.4f | near=%d | success=%d | ' ...
%                  'nB=%.2f | sB=%.2f | leave=%.2f | active=%d | ' ...
%                  'actPen=%.4f | dActPen=%.4f | total=%.4f\n'], ...
%                  this.c, errNorm, r_error, deltaErr, r_progress, ...
%                  precisionBonus, isNear, isSuccess, ...
%                  nearBonus, successBonus, leavePenalty, activeMotors, ...
%                  actionPenalty, actionChangePenalty, reward);
%     end
% end






% % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 24 Huber penalizacion excesiva, afinamiento de V21 y V22 sin ser tan agresivo %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % %
% % % % %function [reward, rewardVector, action] = reward_huber_precision_v7(this, action)
% % ============================================================
% % Reward v7:
% % - Huber loss sobre error actual
% % - Progreso incremental como termino principal
% % - Precision bonus mas fuerte cerca del objetivo
% % - Bonus por near / success mas utiles
% % - Bonus por permanencia en success
% % - Penalizacion por salir de near/success
% % - Penalizacion suave de accion
% % - Penalizacion por cambio brusco de accion
% % ============================================================
% 
%     persistent previousErrNorm prevAction prevNearFlag prevSuccessFlag stableSuccessCount
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(previousErrNorm)
%         previousErrNorm    = [];
%         prevAction         = zeros(size(action));
%         prevNearFlag       = false;
%         prevSuccessFlag    = false;
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     err    = q - q_ref;
%     absErr = abs(err);
%     errNorm = norm(err);
%     meanAbsErr = mean(absErr);
% 
%     % --------------------------------------------------------
%     % Umbrales
%     % --------------------------------------------------------
%     thrSuccess = 0.20;
%     thrNear    = 0.30;
% 
%     isNear    = all(absErr < thrNear);
%     isSuccess = all(absErr < thrSuccess);
% 
%     % --------------------------------------------------------
%     % 1) Penalizacion por error actual (Huber)
%     % --------------------------------------------------------
%     delta = 0.10;
%     huberVals = zeros(size(err));
% 
%     for i = 1:length(err)
%         e = abs(err(i));
%         if e <= delta
%             huberVals(i) = 0.5 * e^2;
%         else
%             huberVals(i) = delta * (e - 0.5 * delta);
%         end
%     end
% 
%     huberMean = mean(huberVals);
% 
%     % Castigo base por error actual
%     r_error = -1.0 * huberMean;
% 
%     % --------------------------------------------------------
%     % 2) Progreso incremental (termino principal)
%     % --------------------------------------------------------
%     if isempty(previousErrNorm) || this.c == 1
%         deltaErr = 0;
%     else
%         deltaErr = previousErrNorm - errNorm;   % positivo si mejora
%     end
% 
%     r_progress = 3.2 * deltaErr;
% 
%     % --------------------------------------------------------
%     % 3) Precision bonus localizado
%     %    Se vuelve mas fuerte al acercarse al objetivo
%     % --------------------------------------------------------
%     precisionBonus = 0;
% 
%     if errNorm < 0.50
%         precisionBonus = precisionBonus + 0.35 * (0.50 - errNorm);
%     end
% 
%     if errNorm < 0.25
%         precisionBonus = precisionBonus + 0.90 * (0.25 - errNorm);
%     end
% 
%     if errNorm < 0.15
%         precisionBonus = precisionBonus + 1.60 * (0.15 - errNorm);
%     end
% 
%     if errNorm < 0.08
%         precisionBonus = precisionBonus + 2.20 * (0.08 - errNorm);
%     end
% 
%     % --------------------------------------------------------
%     % 4) Bonus por near / success
%     % --------------------------------------------------------
%     nearBonus = 0;
%     successBonus = 0;
% 
%     if isNear && ~prevNearFlag
%         nearBonus = 0.45;
%     end
% 
%     if isSuccess && ~prevSuccessFlag
%         successBonus = 1.80;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Premio por permanencia en success
%     % --------------------------------------------------------
%     if isSuccess
%         stableSuccessCount = stableSuccessCount + 1;
%         successBonus = successBonus + 0.10 * min(stableSuccessCount, 10);
%     elseif isNear
%         stableSuccessCount = 0;
%         nearBonus = nearBonus + 0.05;
%     else
%         stableSuccessCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % 6) Penalizacion por salir de zonas buenas
%     % --------------------------------------------------------
%     leavePenalty = 0;
% 
%     if prevSuccessFlag && ~isSuccess
%         leavePenalty = -0.30;
%     elseif prevNearFlag && ~isNear
%         leavePenalty = -0.12;
%     end
% 
%     % --------------------------------------------------------
%     % 7) Penalizacion por magnitud de accion
%     %    Mas suave que en v6 para no volver conservador al agente
%     % --------------------------------------------------------
%     activeMotors = sum(action ~= 0);
%     actionPenalty = -0.010 * activeMotors;
% 
%     % --------------------------------------------------------
%     % 8) Penalizacion por cambio brusco de accion
%     % --------------------------------------------------------
%     actionChangePenalty = -0.018 * mean((action - prevAction).^2);
% 
%     % --------------------------------------------------------
%     % 9) Penalizacion leve por inaccion total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.005;
%     end
% 
%     % --------------------------------------------------------
%     % 10) Bonus extra por muy bajo error medio
%     %     Refuerza control fino multi-motor
%     % --------------------------------------------------------
%     fineControlBonus = 0;
%     if meanAbsErr < 0.12
%         fineControlBonus = 0.60 * (0.12 - meanAbsErr);
%     end
% 
%     % --------------------------------------------------------
%     % 11) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         r_error + ...
%         r_progress + ...
%         precisionBonus + ...
%         nearBonus + ...
%         successBonus + ...
%         leavePenalty + ...
%         actionPenalty + ...
%         actionChangePenalty + ...
%         inactivityPenalty + ...
%         fineControlBonus;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     previousErrNorm  = errNorm;
%     prevAction       = action;
%     prevNearFlag     = isNear;
%     prevSuccessFlag  = isSuccess;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW V7] step=%d | errNorm=%.4f | meanAbsErr=%.4f | ' ...
%                  'r_err=%.4f | dErr=%.4f | r_prog=%.4f | prec=%.4f | ' ...
%                  'near=%d | success=%d | nB=%.2f | sB=%.2f | leave=%.2f | ' ...
%                  'active=%d | actPen=%.4f | dActPen=%.4f | fine=%.4f | total=%.4f\n'], ...
%                  this.c, errNorm, meanAbsErr, ...
%                  r_error, deltaErr, r_progress, precisionBonus, ...
%                  isNear, isSuccess, nearBonus, successBonus, leavePenalty, ...
%                  activeMotors, actionPenalty, actionChangePenalty, ...
%                  fineControlBonus, reward);
%     end
% end






% % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 25 SIN q_ref %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % %
% % % % % %function [reward, rewardVector, action] = reward_encoder_control_diagnostic_v1(this, action)
% % ============================================================
% % Reward de diagnostico SIN q_ref
% %
% % Objetivo:
% % - comprobar si el problema principal viene de q_ref
% % - premiar movimiento real del encoder
% % - penalizar inaccion
% % - penalizar cambios bruscos
% % - premiar control estable y util
% %
% % NOTA:
% % Esta reward NO aprende tracking de referencia.
% % Sirve para evaluar controlabilidad y calidad del estado.
% % ============================================================
% 
%     persistent prevQ prevAction prevDq stableMotionCount
% 
%     % --------------------------------------------------------
%     % Reset por episodio
%     % --------------------------------------------------------
%     if this.c == 1 || isempty(prevQ)
%         prevQ = [];
%         prevAction = zeros(size(action));
%         prevDq = zeros(1,4);
%         stableMotionCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % Estado actual
%     % --------------------------------------------------------
%     q = this.adjustEnc(end,:);   % 1x4, encoder normalizado actual
% 
%     if isempty(prevQ)
%         dq = zeros(size(q));
%     else
%         dq = q - prevQ;
%     end
% 
%     dqNorm = norm(dq);
%     qMean = mean(q);
% 
%     % --------------------------------------------------------
%     % 1) Premio por movimiento real del encoder
%     %    Queremos que la accion produzca cambio real
%     % --------------------------------------------------------
%     r_motion = 2.0 * dqNorm;
% 
%     % --------------------------------------------------------
%     % 2) Premio por movimiento moderado-util
%     %    Penaliza tanto no moverse como cambios exagerados
%     % --------------------------------------------------------
%     targetMotion = 0.08;
%     r_motion_band = -1.5 * abs(dqNorm - targetMotion);
% 
%     % --------------------------------------------------------
%     % 3) Premio por continuidad/suavidad del movimiento
%     %    Si dq actual se parece al anterior, favorece estabilidad
%     % --------------------------------------------------------
%     dqChange = dq - prevDq;
%     r_smooth_motion = -0.8 * norm(dqChange);
% 
%     % --------------------------------------------------------
%     % 4) Penalizacion por inaccion total
%     % --------------------------------------------------------
%     inactivityPenalty = 0;
%     if all(action == 0)
%         inactivityPenalty = -0.08;
%     end
% 
%     if dqNorm < 1e-3
%         inactivityPenalty = inactivityPenalty - 0.12;
%     end
% 
%     % --------------------------------------------------------
%     % 5) Penalizacion por accion excesiva
%     % --------------------------------------------------------
%     activeMotors = sum(action ~= 0);
%     actionPenalty = -0.015 * activeMotors;
% 
%     % --------------------------------------------------------
%     % 6) Penalizacion por cambio brusco de accion
%     % --------------------------------------------------------
%     actionChangePenalty = -0.025 * mean((action - prevAction).^2);
% 
%     % --------------------------------------------------------
%     % 7) Premio por movimiento sostenido util
%     % --------------------------------------------------------
%     stableBonus = 0;
%     if dqNorm > 0.02 && dqNorm < 0.20
%         stableMotionCount = stableMotionCount + 1;
%         stableBonus = 0.03 * min(stableMotionCount, 10);
%     else
%         stableMotionCount = 0;
%     end
% 
%     % --------------------------------------------------------
%     % 8) Penalizacion por saturacion prolongada del estado
%     %    Evita quedarse pegado cerca de 0 o 1 sin dinamica
%     % --------------------------------------------------------
%     nearLower = mean(q < 0.05);
%     nearUpper = mean(q > 0.95);
% 
%     saturationPenalty = 0;
%     if dqNorm < 0.01
%         saturationPenalty = -0.10 * (nearLower + nearUpper);
%     end
% 
%     % --------------------------------------------------------
%     % 9) Penalizacion por oscilacion muy brusca
%     % --------------------------------------------------------
%     oscillationPenalty = 0;
%     if ~isempty(prevQ)
%         if sign(sum(dq)) ~= sign(sum(prevDq)) && dqNorm > 0.05
%             oscillationPenalty = -0.05;
%         end
%     end
% 
%     % --------------------------------------------------------
%     % 10) Reward total
%     % --------------------------------------------------------
%     reward = ...
%         r_motion + ...
%         r_motion_band + ...
%         r_smooth_motion + ...
%         inactivityPenalty + ...
%         actionPenalty + ...
%         actionChangePenalty + ...
%         stableBonus + ...
%         saturationPenalty + ...
%         oscillationPenalty;
% 
%     % --------------------------------------------------------
%     % Reward vector compatible
%     % --------------------------------------------------------
%     rewardVector = reward * ones(1, length(action));
% 
%     % --------------------------------------------------------
%     % Actualizar memoria
%     % --------------------------------------------------------
%     prevQ = q;
%     prevAction = action;
%     prevDq = dq;
% 
%     % --------------------------------------------------------
%     % Debug opcional
%     % --------------------------------------------------------
%     if this.verbose && (this.c == 1 || mod(this.c,5) == 1)
%         fprintf(['[RW ENC DIAG] step=%d | dqNorm=%.4f | qMean=%.4f | ' ...
%                  'r_motion=%.4f | r_band=%.4f | r_smooth=%.4f | ' ...
%                  'inactive=%.4f | actPen=%.4f | dActPen=%.4f | ' ...
%                  'stable=%.4f | sat=%.4f | osc=%.4f | total=%.4f\n'], ...
%                  this.c, dqNorm, qMean, ...
%                  r_motion, r_motion_band, r_smooth_motion, ...
%                  inactivityPenalty, actionPenalty, actionChangePenalty, ...
%                  stableBonus, saturationPenalty, oscillationPenalty, reward);
%     end
% end





% % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 26 SIN q_ref %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % %
% % % % % % %function [reward, rewardVector, action] = reward_encoder_control_v2(this, action)
% 
%     persistent prevQ prevAction actionHistory
% 
%     if this.c == 1 || isempty(prevQ)
%         prevQ = [];
%         prevAction = zeros(size(action));
%         actionHistory = [];
%     end
% 
%     q = this.adjustEnc(end,:);
% 
%     if isempty(prevQ)
%         dq = zeros(size(q));
%     else
%         dq = q - prevQ;
%     end
% 
%     dqNorm = norm(dq);
% 
%     % =========================================================
%     % 1) MOVIMIENTO BASE
%     % =========================================================
%     r_motion = 2.5 * dqNorm;
% 
%     % =========================================================
%     % 2) DIRECCIONALIDAD (CLAVE NUEVA)
%     % =========================================================
%     dirReward = 0;
%     for i = 1:length(action)
%         if action(i) ~= 0
%             dirReward = dirReward + action(i) * dq(i);
%         end
%     end
% 
%     r_direction = 3.0 * dirReward;
% 
%     % =========================================================
%     % 3) BANDA DE MOVIMIENTO ÓPTIMA
%     % =========================================================
%     target = 0.08;
%     r_band = -1.5 * abs(dqNorm - target);
% 
%     % =========================================================
%     % 4) SUAVIDAD
%     % =========================================================
%     if isempty(prevQ)
%         r_smooth = 0;
%     else
%         dqChange = dq - (prevQ - prevQ); % simplificado
%         r_smooth = -0.8 * norm(dqChange);
%     end
% 
%     % =========================================================
%     % 5) PENALIZAR INACCIÓN
%     % =========================================================
%     inactivity = 0;
%     if all(action == 0)
%         inactivity = -0.1;
%     end
% 
%     if dqNorm < 1e-3
%         inactivity = inactivity - 0.1;
%     end
% 
%     % =========================================================
%     % 6) PENALIZAR USO REPETIDO DE ACCIONES (ANTI-COLLAPSE)
%     % =========================================================
%     actionHistory = [actionHistory; action];
% 
%     if size(actionHistory,1) > 20
%         actionHistory(1,:) = [];
%     end
% 
%     uniqueActions = unique(actionHistory, 'rows');
%     diversityRatio = size(uniqueActions,1) / size(actionHistory,1);
% 
%     r_diversity = 0.5 * diversityRatio;
% 
%     % =========================================================
%     % 7) PENALIZAR CAMBIOS BRUSCOS
%     % =========================================================
%     r_action_change = -0.03 * mean((action - prevAction).^2);
% 
%     % =========================================================
%     % 8) REWARD TOTAL
%     % =========================================================
%     reward = ...
%         r_motion + ...
%         r_direction + ...
%         r_band + ...
%         r_smooth + ...
%         inactivity + ...
%         r_diversity + ...
%         r_action_change;
% 
%     rewardVector = reward * ones(1, length(action));
% 
%     % actualizar memoria
%     prevQ = q;
%     prevAction = action;
% 
%     % debug
%     if this.verbose && mod(this.c,5)==1
%         fprintf('[RW V2] dq=%.4f dir=%.4f div=%.3f total=%.4f\n', ...
%             dqNorm, dirReward, diversityRatio, reward);
%     end
% end




% % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 27 no colapsa la politica %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % %
% % % % % % %function [reward, rewardVector, action] = reward_encoder_control_v3(this, action)
% % ============================================================
% % Reward v3: directional control without relying on q_ref
% % Compatible with rewardFunctionSelector
% % Returns: reward, rewardVector, action
% % ============================================================
% 
%     persistent prevQ prevAction repeatCount prevMoveQuality
% 
%     if isempty(prevQ) || this.c <= 1
%         q = getCurrentQ(this);
%         prevQ = q;
%         prevAction = zeros(size(action));
%         repeatCount = 0;
%         prevMoveQuality = 0;
% 
%         reward = 0;
%         rewardVector = zeros(1,6);
%         return;
%     end
% 
%     q = getCurrentQ(this);
%     a = action(:);
%     dq = q - prevQ;
%     effectNorm = norm(dq, 2);
% 
%     moveReward = 2.0 * tanh(6.0 * effectNorm);
% 
%     dirScore = 0;
%     for i = 1:length(a)
%         if a(i) == 0
%             dirScore = dirScore + max(0, 1 - abs(dq(i))/0.03);
%         else
%             dirScore = dirScore + sign(a(i)) * signWithDeadzone(dq(i), 0.005);
%         end
%     end
%     dirScore = dirScore / length(a);
%     dirReward = 1.5 * dirScore;
% 
%     moveQuality = 0.6 * effectNorm + 0.4 * max(dirScore, -1);
%     dProgress = moveQuality - prevMoveQuality;
%     progressReward = 2.5 * tanh(8.0 * dProgress);
% 
%     if effectNorm < 0.015
%         deadPenalty = -2.0;
%     elseif effectNorm < 0.03
%         deadPenalty = -0.8;
%     else
%         deadPenalty = 0;
%     end
% 
%     if isequal(a', prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 3
%         repeatPenalty = -0.15 * min(repeatCount - 2, 10);
%     else
%         repeatPenalty = 0;
%     end
% 
%     smoothPenalty = -0.8 * max(0, effectNorm - 0.18);
% 
%     if effectNorm > 0.02 && dirScore < 0
%         regressionPenalty = -1.5 * abs(dirScore);
%     else
%         regressionPenalty = 0;
%     end
% 
%     reward = moveReward + dirReward + progressReward + ...
%              deadPenalty + repeatPenalty + smoothPenalty + regressionPenalty;
% 
%     reward = max(min(reward, 6), -6);
% 
%     rewardVector = [moveReward, dirReward, progressReward, ...
%                     deadPenalty, repeatPenalty, smoothPenalty + regressionPenalty];
% 
%     prevQ = q;
%     prevAction = a';
%     prevMoveQuality = moveQuality;
% end
% 
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_control_v3: No normalized q source found.');
%     end
% end
% 
% function s = signWithDeadzone(x, thr)
%     if abs(x) < thr
%         s = 0;
%     else
%         s = sign(x);
%     end
% end




% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 28 mejora a version 26 %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % %
% % % % % % % function [reward, rewardVector, action] = reward_encoder_control_v4(this, action)
% % ============================================================
% % Reward v4: simple directional encoder control
% % ============================================================
% % Design goals:
% % - keep the stability of v2
% % - avoid the self-reinforcing progress term from v3
% % - softly encourage action-effect consistency
% % - discourage dead-zone and repeated-action collapse
% %
% % Returns:
% %   reward       : scalar
% %   rewardVector : diagnostic components
% %   action       : passthrough action
% %
% % Assumptions:
% % - this.adjustEnc(end,:) contains normalized q in [0,1]
% % - action is 1x4 in {-1,0,1}
% % - this.c is step index inside episode
% 
%     persistent prevQ prevAction repeatCount
% 
%     % -------------------------
%     % Reset at episode start
%     % -------------------------
%     if isempty(prevQ) || this.c <= 1
%         q = getCurrentQ(this);
%         prevQ = q;
%         prevAction = action;
%         repeatCount = 0;
% 
%         reward = 0;
%         rewardVector = zeros(1,5);
%         return;
%     end
% 
%     % -------------------------
%     % Current state
%     % -------------------------
%     q = getCurrentQ(this);      % 4x1
%     a = action(:);              % 4x1
%     dq = q - prevQ;             % observed effect
%     effectNorm = norm(dq, 2);
% 
%     % =========================================================
%     % 1) EFFECT REWARD
%     % =========================================================
%     % Reward real motion, but with soft saturation
%     effectReward = 1.8 * tanh(7 * effectNorm);
% 
%     % =========================================================
%     % 2) DIRECTION REWARD
%     % =========================================================
%     % Only count motors that are actively commanded (+1 or -1)
%     activeMask = abs(a) > 0;
%     nActive = sum(activeMask);
% 
%     if nActive > 0
%         dirTerms = sign(a(activeMask)) .* signWithDeadzoneVec(dq(activeMask), 0.004);
%         dirScore = mean(dirTerms);   % approx in [-1,1]
%     else
%         dirScore = 0;
%     end
% 
%     directionReward = 2.2 * dirScore;
% 
%     % =========================================================
%     % 3) DEAD-ZONE PENALTY
%     % =========================================================
%     if effectNorm < 0.012
%         deadPenalty = -1.8;
%     elseif effectNorm < 0.025
%         deadPenalty = -0.6;
%     else
%         deadPenalty = 0;
%     end
% 
%     % =========================================================
%     % 4) REPEATED ACTION PENALTY
%     % =========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 4
%         repeatPenalty = -0.10 * min(repeatCount - 3, 12);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % =========================================================
%     % 5) SMOOTHNESS PENALTY
%     % =========================================================
%     % Penalize only very large movements
%     smoothPenalty = -0.5 * max(0, effectNorm - 0.16);
% 
%     % =========================================================
%     % 6) MISMATCH PENALTY
%     % =========================================================
%     % Extra penalty when there is movement but opposite direction
%     if effectNorm > 0.02 && dirScore < 0
%         mismatchPenalty = -1.2 * abs(dirScore);
%     else
%         mismatchPenalty = 0;
%     end
% 
%     % =========================================================
%     % FINAL REWARD
%     % =========================================================
%     reward = effectReward + directionReward + deadPenalty + ...
%              repeatPenalty + smoothPenalty + mismatchPenalty;
% 
%     % Stability clip
%     reward = max(min(reward, 5), -5);
% 
%     % Diagnostic vector
%     rewardVector = [effectReward, directionReward, deadPenalty, ...
%                     repeatPenalty, smoothPenalty + mismatchPenalty];
% 
%     % Update persistent state
%     prevQ = q;
%     prevAction = action;
% end
% 
% % ============================================================
% % Helper: get normalized q
% % ============================================================
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_control_v4: No normalized q source found.');
%     end
% end
% 
% % ============================================================
% % Helper: sign with deadzone for vectors
% % ============================================================
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x > thr) = 1;
%     s(x < -thr) = -1;
% end






% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 29 mejora a version 26 con suaves modificaciones %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % %
% % % % % % %function [reward, rewardVector, action] = reward_encoder_control_v21(this, action)
% ============================================================
% Reward v2.1
% Base philosophy:
%   - reward real movement
%   - penalize dead-zone
%   - add soft direction bonus
%   - add very soft repeated-action penalty
%
% Outputs:
%   reward       : scalar reward
%   rewardVector : diagnostic vector
%   action       : passthrough action
%
% Assumptions:
%   - this.adjustEnc(end,:) contains normalized q in [0,1]
%   - action is 1x4 in {-1,0,1}
%   - this.c is the current step index within episode
% ============================================================
% 
%     persistent prevQ prevAction repeatCount
% 
%     % ========================================================
%     % RESET AT EPISODE START
%     % ========================================================
%     if isempty(prevQ) || this.c <= 1
%         q = getCurrentQ(this);
% 
%         prevQ = q;
%         prevAction = action;
%         repeatCount = 0;
% 
%         reward = 0;
%         rewardVector = zeros(1,6);
%         return;
%     end
% 
%     % ========================================================
%     % CURRENT STATE
%     % ========================================================
%     q = getCurrentQ(this);      % 4x1
%     dq = q - prevQ;             % observed motion
%     a  = action(:);             % 4x1
% 
%     effectNorm = norm(dq, 2);
% 
%     % ========================================================
%     % 1) BASE MOVEMENT REWARD
%     % ========================================================
%     % Reward real movement, softly saturated
%     moveReward = 2.2 * tanh(6.0 * effectNorm);
% 
%     % ========================================================
%     % 2) DEAD-ZONE PENALTY
%     % ========================================================
%     if effectNorm < 0.012
%         deadPenalty = -1.2;
%     elseif effectNorm < 0.025
%         deadPenalty = -0.35;
%     else
%         deadPenalty = 0;
%     end
% 
%     % ========================================================
%     % 3) SOFT DIRECTION BONUS
%     % ========================================================
%     % Only evaluate motors with nonzero command
%     activeMask = abs(a) > 0;
%     nActive = sum(activeMask);
% 
%     if nActive > 0
%         dqActive = dq(activeMask);
%         aActive  = a(activeMask);
% 
%         % +1 if dq follows action sign, -1 if opposite, 0 if tiny motion
%         dirTerms = sign(aActive) .* signWithDeadzoneVec(dqActive, 0.004);
%         dirScore = mean(dirTerms);   % approx [-1,1]
%     else
%         dirScore = 0;
%     end
% 
%     % Small positive incentive
%     dirBonus = 0.45 * dirScore;
% 
%     % Mild extra penalty only if movement exists and direction is wrong
%     if effectNorm > 0.02 && dirScore < 0
%         dirPenalty = -0.25 * abs(dirScore);
%     else
%         dirPenalty = 0;
%     end
% 
%     % ========================================================
%     % 4) VERY SOFT ANTI-REPEAT PENALTY
%     % ========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 5
%         repeatPenalty = -0.05 * min(repeatCount - 4, 10);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % ========================================================
%     % 5) VERY LIGHT SMOOTHNESS PENALTY
%     % ========================================================
%     % Only punish very large jumps
%     smoothPenalty = -0.25 * max(0, effectNorm - 0.18);
% 
%     % ========================================================
%     % 6) SMALL ACTIVITY BONUS
%     % ========================================================
%     % Slight encouragement for meaningful non-dead movement
%     if effectNorm >= 0.025
%         activityBonus = 0.15;
%     else
%         activityBonus = 0;
%     end
% 
%     % ========================================================
%     % FINAL REWARD
%     % ========================================================
%     reward = moveReward + deadPenalty + dirBonus + ...
%              dirPenalty + repeatPenalty + smoothPenalty + activityBonus;
% 
%     % Mild clipping for stability
%     reward = max(min(reward, 6), -6);
% 
%     % ========================================================
%     % DIAGNOSTIC VECTOR
%     % ========================================================
%     rewardVector = [moveReward, ...
%                     deadPenalty, ...
%                     dirBonus, ...
%                     dirPenalty, ...
%                     repeatPenalty, ...
%                     smoothPenalty + activityBonus];
% 
%     % ========================================================
%     % UPDATE PERSISTENT STATE
%     % ========================================================
%     prevQ = q;
%     prevAction = action;
% end
% 
% % ============================================================
% % Helper: get normalized q
% % ============================================================
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_control_v21: No normalized q source found.');
%     end
% end
% 
% % ============================================================
% % Helper: sign with deadzone for vectors
% % ============================================================
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x > thr)  = 1;
%     s(x < -thr) = -1;
% end






% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 30 mejora pequena a version 26 con suaves modificaciones %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % %
% % % % % % % %function [reward, rewardVector, action] = reward_encoder_control_v205(this, action)
% % ============================================================
% % Reward v2.05
% % Conservative refinement of encoder_control_v2
% %
% % Goals:
% % - preserve the useful behavior of v2
% % - softly reward action-effect directional consistency
% % - very lightly discourage extreme action repetition
% % - avoid over-regularization
% %
% % Outputs:
% %   reward       : scalar reward
% %   rewardVector : diagnostic vector
% %   action       : passthrough action
% %
% % Assumptions:
% %   - this.adjustEnc(end,:) contains normalized q in [0,1]
% %   - action is 1x4 in {-1,0,1}
% %   - this.c is the current step index within episode
% % ============================================================
% 
%     persistent prevQ prevAction repeatCount
% 
%     % ========================================================
%     % RESET AT EPISODE START
%     % ========================================================
%     if isempty(prevQ) || this.c <= 1
%         q = getCurrentQ(this);
% 
%         prevQ = q;
%         prevAction = action;
%         repeatCount = 0;
% 
%         reward = 0;
%         rewardVector = zeros(1,7);
%         return;
%     end
% 
%     % ========================================================
%     % CURRENT STATE
%     % ========================================================
%     q = getCurrentQ(this);      % 4x1
%     dq = q - prevQ;             % observed motion
%     a  = action(:);             % 4x1
% 
%     effectNorm = norm(dq, 2);
% 
%     % ========================================================
%     % 1) BASE MOVEMENT REWARD  (main signal)
%     % ========================================================
%     % Keep this term dominant
%     moveReward = 2.4 * tanh(6.0 * effectNorm);
% 
%     % ========================================================
%     % 2) DEAD-ZONE PENALTY
%     % ========================================================
%     if effectNorm < 0.010
%         deadPenalty = -0.90;
%     elseif effectNorm < 0.020
%         deadPenalty = -0.20;
%     else
%         deadPenalty = 0;
%     end
% 
%     % ========================================================
%     % 3) SMALL ACTIVITY BONUS
%     % ========================================================
%     % Reward meaningful motion without exaggerating it
%     if effectNorm >= 0.020
%         activityBonus = 0.10;
%     else
%         activityBonus = 0;
%     end
% 
%     % ========================================================
%     % 4) VERY WEAK DIRECTION BONUS
%     % ========================================================
%     % Only nonzero commanded motors are evaluated
%     activeMask = abs(a) > 0;
%     nActive = sum(activeMask);
% 
%     if nActive > 0
%         dqActive = dq(activeMask);
%         aActive  = a(activeMask);
% 
%         dirTerms = sign(aActive) .* signWithDeadzoneVec(dqActive, 0.004);
%         dirScore = mean(dirTerms);   % approx [-1,1]
%     else
%         dirScore = 0;
%     end
% 
%     % Very small bonus: enough to bias learning, not enough to dominate
%     dirBonus = 0.18 * dirScore;
% 
%     % ========================================================
%     % 5) VERY MILD WRONG-DIRECTION PENALTY
%     % ========================================================
%     % Only penalize if movement is real and direction is clearly opposite
%     if effectNorm > 0.035 && dirScore < -0.25
%         wrongDirPenalty = -0.10 * abs(dirScore);
%     else
%         wrongDirPenalty = 0;
%     end
% 
%     % ========================================================
%     % 6) ALMOST SYMBOLIC ANTI-REPEAT PENALTY
%     % ========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     % Start only after many repeated steps
%     if repeatCount >= 7
%         repeatPenalty = -0.02 * min(repeatCount - 6, 10);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % ========================================================
%     % 7) VERY LIGHT OVERSHOOT PENALTY
%     % ========================================================
%     % Only punish clearly excessive movement
%     if effectNorm > 0.20
%         overshootPenalty = -0.10 * (effectNorm - 0.20);
%     else
%         overshootPenalty = 0;
%     end
% 
%     % ========================================================
%     % FINAL REWARD
%     % ========================================================
%     reward = moveReward + deadPenalty + activityBonus + ...
%              dirBonus + wrongDirPenalty + repeatPenalty + overshootPenalty;
% 
%     % Mild clip for stability
%     reward = max(min(reward, 6), -6);
% 
%     % ========================================================
%     % DIAGNOSTIC VECTOR
%     % ========================================================
%     rewardVector = [moveReward, ...
%                     deadPenalty, ...
%                     activityBonus, ...
%                     dirBonus, ...
%                     wrongDirPenalty, ...
%                     repeatPenalty, ...
%                     overshootPenalty];
% 
%     % ========================================================
%     % UPDATE PERSISTENT STATE
%     % ========================================================
%     prevQ = q;
%     prevAction = action;
% end
% 
% % ============================================================
% % Helper: get normalized q
% % ============================================================
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_control_v205: No normalized q source found.');
%     end
% end
% 
% % ============================================================
% % Helper: sign with deadzone for vectors
% % ============================================================
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x > thr)  = 1;
%     s(x < -thr) = -1;
% end






% % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 31 reward hibrida usa dos bloques con q_ref pero no como principal %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % %
% % % % % % % % function [reward, rewardVector, action] = reward_encoder_intention_v1(this, action)
% % ============================================================
% % Reward: encoder control + intention guidance from q_ref
% %
% % Idea:
% % - Main signal: useful physical movement of q
% % - Secondary signal: consistency between commanded action and observed dq
% % - Auxiliary signal: use q_ref ONLY as intention/trend, not as tracking target
% %
% % Assumptions:
% % - this.adjustEnc(end,:) or this.qLog(end,:) contains normalized q in [0,1]
% % - this.qRefLog(end,:) or this.flexConverted(end,:) contains q_ref-like signal
% % - action is 1x4 in {-1,0,1}
% % - this.c is the current step index within episode
% % ============================================================
% 
%     persistent prevQ prevQRef prevAction repeatCount
% 
%     % ========================================================
%     % RESET AT EPISODE START
%     % ========================================================
%     if isempty(prevQ) || this.c <= 1
%         q    = getCurrentQ(this);
%         qRef = getCurrentQRef(this);
% 
%         prevQ = q;
%         prevQRef = qRef;
%         prevAction = action;
%         repeatCount = 0;
% 
%         reward = 0;
%         rewardVector = zeros(1,10);
%         return;
%     end
% 
%     % ========================================================
%     % CURRENT STATE
%     % ========================================================
%     q    = getCurrentQ(this);      % 4x1
%     qRef = getCurrentQRef(this);   % 4x1
% 
%     dq    = q - prevQ;             % observed physical movement
%     dqRef = qRef - prevQRef;       % intention/trend signal
% 
%     a = action(:);
% 
%     effectNorm = norm(dq, 2);
% 
%     % ========================================================
%     % 1) BASE MOVEMENT REWARD  (main signal)
%     % ========================================================
%     % Keep movement as main reward, but slightly softer than v205
%     moveReward = 2.0 * tanh(7.0 * effectNorm);
% 
%     % ========================================================
%     % 2) DEAD-ZONE PENALTY
%     % ========================================================
%     if effectNorm < 0.008
%         deadPenalty = -1.00;
%     elseif effectNorm < 0.018
%         deadPenalty = -0.25;
%     else
%         deadPenalty = 0;
%     end
% 
%     % ========================================================
%     % 3) SMALL ACTIVITY BONUS
%     % ========================================================
%     if effectNorm >= 0.018 && effectNorm <= 0.12
%         activityBonus = 0.12;
%     else
%         activityBonus = 0;
%     end
% 
%     % ========================================================
%     % 4) ACTION -> MOVEMENT DIRECTION BONUS
%     % ========================================================
%     activeMask = abs(a) > 0;
%     if any(activeMask)
%         dqActive = dq(activeMask);
%         aActive  = a(activeMask);
% 
%         dirTerms = sign(aActive) .* signWithDeadzoneVec(dqActive, 0.004);
%         dirScore = mean(dirTerms);   % in approx [-1,1]
%     else
%         dirScore = 0;
%     end
% 
%     dirBonus = 0.22 * dirScore;
% 
%     % ========================================================
%     % 5) WRONG-DIRECTION PENALTY (command vs observed motion)
%     % ========================================================
%     if effectNorm > 0.035 && dirScore < -0.25
%         wrongDirPenalty = -0.18 * abs(dirScore);
%     else
%         wrongDirPenalty = 0;
%     end
% 
%     % ========================================================
%     % 6) INTENTION TREND BONUS FROM q_ref
%     % ========================================================
%     % IMPORTANT:
%     % q_ref is NOT used as absolute target.
%     % Only its local trend/sign is used as "intention".
%     refActiveMask = abs(dqRef) > 0.010;
% 
%     if any(refActiveMask)
%         dqIntent  = signWithDeadzoneVec(dq(refActiveMask), 0.004);
%         refIntent = signWithDeadzoneVec(dqRef(refActiveMask), 0.010);
% 
%         trendTerms = dqIntent .* refIntent;
%         trendScore = mean(trendTerms);   % [-1,1]
%     else
%         trendScore = 0;
%     end
% 
%     % Keep it auxiliary, not dominant
%     intentionBonus = 0.35 * max(trendScore, 0);
% 
%     % ========================================================
%     % 7) CONTRADICTION PENALTY AGAINST INTENTION
%     % ========================================================
%     % Penalize only if q_ref shows clear intention and q moves opposite
%     if any(refActiveMask) && trendScore < -0.30 && effectNorm > 0.03
%         contradictionPenalty = -0.35 * abs(trendScore);
%     else
%         contradictionPenalty = 0;
%     end
% 
%     % ========================================================
%     % 8) ANTI-REPEAT PENALTY
%     % ========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 8
%         repeatPenalty = -0.03 * min(repeatCount - 7, 12);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % ========================================================
%     % 9) VERY LIGHT OVERSHOOT PENALTY
%     % ========================================================
%     if effectNorm > 0.18
%         overshootPenalty = -0.18 * (effectNorm - 0.18);
%     else
%         overshootPenalty = 0;
%     end
% 
%     % ========================================================
%     % 10) STABILITY BONUS
%     % ========================================================
%     % Reward moderate useful motion, not extreme motion
%     if effectNorm >= 0.02 && effectNorm <= 0.08 && dirScore > 0
%         stabilityBonus = 0.10;
%     else
%         stabilityBonus = 0;
%     end
% 
%     % ========================================================
%     % FINAL REWARD
%     % ========================================================
%     reward = moveReward ...
%            + deadPenalty ...
%            + activityBonus ...
%            + dirBonus ...
%            + wrongDirPenalty ...
%            + intentionBonus ...
%            + contradictionPenalty ...
%            + repeatPenalty ...
%            + overshootPenalty ...
%            + stabilityBonus;
% 
%     % Mild clip
%     reward = max(min(reward, 6), -6);
% 
%     % ========================================================
%     % DIAGNOSTIC VECTOR
%     % ========================================================
%     rewardVector = [moveReward, ...
%                     deadPenalty, ...
%                     activityBonus, ...
%                     dirBonus, ...
%                     wrongDirPenalty, ...
%                     intentionBonus, ...
%                     contradictionPenalty, ...
%                     repeatPenalty, ...
%                     overshootPenalty, ...
%                     stabilityBonus];
% 
%     % ========================================================
%     % UPDATE PERSISTENT STATE
%     % ========================================================
%     prevQ = q;
%     prevQRef = qRef;
%     prevAction = action;
% end
% 
% % ============================================================
% % Helper: get normalized q
% % ============================================================
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_intention_v1: No normalized q source found.');
%     end
% end
% 
% % ============================================================
% % Helper: get q_ref-like intention signal
% % ============================================================
% function qRef = getCurrentQRef(this)
%     if isprop(this, 'qRefLog') && ~isempty(this.qRefLog)
%         qRef = this.qRefLog(end,:)';
%     elseif isprop(this, 'flexConverted') && ~isempty(this.flexConverted)
%         qRef = this.flexConverted(end,:)';
%     else
%         error('reward_encoder_intention_v1: No qRef source found.');
%     end
% end
% 
% % ============================================================
% % Helper: sign with deadzone for vectors
% % ============================================================
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x > thr)  = 1;
%     s(x < -thr) = -1;
% end







% % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 32 reward hibrida usa dos bloques con q_ref pero no como principal mejora a V31 %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% MEJOR COMPORTAMIENTO %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% POR TODAS LAS ARTICULACIONES %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % %
% % function [reward, rewardVector, action] = reward_encoder_intention_v2(this, action)
% % ============================================================
% % Reward v2: encoder control + intention guidance from q_ref
% %
% % Main goal:
% % - encourage useful movement
% % - reduce dead-zone
% % - improve direction consistency
% % - avoid collapse to few repeated actions
% %
% % q_ref is used only as intention/trend, NOT as tracking target
% % ============================================================
% 
%     persistent prevQ prevQRef prevAction repeatCount actionHistory
% 
%     % ========================================================
%     % RESET
%     % ========================================================
%     if isempty(prevQ) || this.c <= 1
%         q    = getCurrentQ(this);
%         qRef = getCurrentQRef(this);
% 
%         prevQ = q;
%         prevQRef = qRef;
%         prevAction = action;
%         repeatCount = 0;
%         actionHistory = zeros(6, numel(action));   % ventana corta
% 
%         reward = 0;
%         rewardVector = zeros(1,11);
%         return;
%     end
% 
%     % ========================================================
%     % CURRENT STATE
%     % ========================================================
%     q    = getCurrentQ(this);
%     qRef = getCurrentQRef(this);
% 
%     dq    = q - prevQ;
%     dqRef = qRef - prevQRef;
% 
%     a = action(:);
%     effectNorm = norm(dq, 2);
% 
%     % ========================================================
%     % 1) BASE MOVEMENT REWARD
%     % ========================================================
%     moveReward = 1.8 * tanh(8.0 * effectNorm);
% 
%     % ========================================================
%     % 2) DEAD-ZONE PENALTY (stronger)
%     % ========================================================
%     if effectNorm < 0.008
%         deadPenalty = -1.40;
%     elseif effectNorm < 0.018
%         deadPenalty = -0.45;
%     else
%         deadPenalty = 0;
%     end
% 
%     % ========================================================
%     % 3) ACTIVITY BONUS (moderate useful movement)
%     % ========================================================
%     if effectNorm >= 0.02 && effectNorm <= 0.10
%         activityBonus = 0.15;
%     else
%         activityBonus = 0;
%     end
% 
%     % ========================================================
%     % 4) ACTION -> MOVEMENT DIRECTION BONUS
%     % ========================================================
%     activeMask = abs(a) > 0;
%     if any(activeMask)
%         dqActive = dq(activeMask);
%         aActive  = a(activeMask);
% 
%         dirTerms = sign(aActive) .* signWithDeadzoneVec(dqActive, 0.004);
%         dirScore = mean(dirTerms);
%     else
%         dirScore = 0;
%     end
% 
%     dirBonus = 0.30 * max(dirScore, 0);
% 
%     % ========================================================
%     % 5) WRONG-DIRECTION PENALTY (stronger)
%     % ========================================================
%     if effectNorm > 0.025 && dirScore < 0
%         wrongDirPenalty = -0.45 * abs(dirScore);
%     else
%         wrongDirPenalty = 0;
%     end
% 
%     % ========================================================
%     % 6) INTENTION TREND BONUS FROM q_ref
%     % ========================================================
%     refActiveMask = abs(dqRef) > 0.010;
% 
%     if any(refActiveMask)
%         dqIntent  = signWithDeadzoneVec(dq(refActiveMask), 0.004);
%         refIntent = signWithDeadzoneVec(dqRef(refActiveMask), 0.010);
% 
%         trendTerms = dqIntent .* refIntent;
%         trendScore = mean(trendTerms);
%     else
%         trendScore = 0;
%     end
% 
%     intentionBonus = 0.25 * max(trendScore, 0);
% 
%     % ========================================================
%     % 7) CONTRADICTION PENALTY AGAINST INTENTION (stronger)
%     % ========================================================
%     if any(refActiveMask) && trendScore < 0 && effectNorm > 0.025
%         contradictionPenalty = -0.50 * abs(trendScore);
%     else
%         contradictionPenalty = 0;
%     end
% 
%     % ========================================================
%     % 8) ANTI-REPEAT PENALTY
%     % ========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 6
%         repeatPenalty = -0.05 * min(repeatCount - 5, 12);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % ========================================================
%     % 9) SHORT-WINDOW ACTION DIVERSITY BONUS
%     % ========================================================
%     actionHistory = [actionHistory(2:end,:); action(:)'];
%     uniqueCount = size(unique(actionHistory, 'rows'), 1);
% 
%     if this.c > 8
%         diversityBonus = 0.05 * min(uniqueCount - 1, 4);
%     else
%         diversityBonus = 0;
%     end
% 
%     % ========================================================
%     % 10) OVERSHOOT PENALTY
%     % ========================================================
%     if effectNorm > 0.16
%         overshootPenalty = -0.25 * (effectNorm - 0.16);
%     else
%         overshootPenalty = 0;
%     end
% 
%     % ========================================================
%     % 11) STABILITY BONUS
%     % ========================================================
%     if effectNorm >= 0.025 && effectNorm <= 0.08 && dirScore > 0 && trendScore >= 0
%         stabilityBonus = 0.14;
%     else
%         stabilityBonus = 0;
%     end
% 
%     % ========================================================
%     % FINAL REWARD
%     % ========================================================
%     reward = moveReward ...
%            + deadPenalty ...
%            + activityBonus ...
%            + dirBonus ...
%            + wrongDirPenalty ...
%            + intentionBonus ...
%            + contradictionPenalty ...
%            + repeatPenalty ...
%            + diversityBonus ...
%            + overshootPenalty ...
%            + stabilityBonus;
% 
%     reward = max(min(reward, 6), -6);
% 
%     rewardVector = [moveReward, ...
%                     deadPenalty, ...
%                     activityBonus, ...
%                     dirBonus, ...
%                     wrongDirPenalty, ...
%                     intentionBonus, ...
%                     contradictionPenalty, ...
%                     repeatPenalty, ...
%                     diversityBonus, ...
%                     overshootPenalty, ...
%                     stabilityBonus];
% 
%     % ========================================================
%     % UPDATE
%     % ========================================================
%     prevQ = q;
%     prevQRef = qRef;
%     prevAction = action;
% end
% 
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_intention_v2: No normalized q source found.');
%     end
% end
% 
% function qRef = getCurrentQRef(this)
%     if isprop(this, 'qRefLog') && ~isempty(this.qRefLog)
%         qRef = this.qRefLog(end,:)';
%     elseif isprop(this, 'flexConverted') && ~isempty(this.flexConverted)
%         qRef = this.flexConverted(end,:)';
%     else
%         error('reward_encoder_intention_v2: No qRef source found.');
%     end
% end
% 
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x > thr)  = 1;
%     s(x < -thr) = -1;
% end





% % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 33 reward hibrida usa dos bloques con q_ref pero no como principal mejora a V32 %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % %
% % %function [reward, rewardVector, action] = reward_encoder_intention_v3(this, action)
% % ============================================================
% % Reward v3: encoder control + intention guidance from q_ref
% %
% % Main idea:
% % - Encourage useful physical movement of q
% % - Discourage dead-zone
% % - Reward consistency between action and observed dq
% % - Use q_ref ONLY as intention/trend, NOT as tracking target
% % - Discourage collapse to repeated actions
% %
% % Expected action:
% %   action = 1x4 with values in {-1,0,1}
% %
% % Expected signals:
% %   q    -> normalized encoder state
% %   qRef -> auxiliary intention signal
% %
% % Output:
% %   reward       -> scalar reward
% %   rewardVector -> diagnostic decomposition
% %
% % ============================================================
% 
%     persistent prevQ prevQRef prevAction repeatCount actionHistory
% 
%     % ========================================================
%     % RESET AT EPISODE START
%     % ========================================================
%     if isempty(prevQ) || this.c <= 1
%         q    = getCurrentQ(this);
%         qRef = getCurrentQRef(this);
% 
%         prevQ = q;
%         prevQRef = qRef;
%         prevAction = action;
%         repeatCount = 0;
% 
%         % Short rolling window for local action diversity
%         actionHistory = zeros(6, numel(action));
% 
%         reward = 0;
%         rewardVector = zeros(1,11);
%         return;
%     end
% 
%     % ========================================================
%     % CURRENT STATE
%     % ========================================================
%     q    = getCurrentQ(this);      % column vector
%     qRef = getCurrentQRef(this);   % column vector
% 
%     dq    = q - prevQ;             % physical motion actually observed
%     dqRef = qRef - prevQRef;       % intention / trend only
% 
%     a = action(:);
%     effectNorm = norm(dq, 2);
% 
%     % ========================================================
%     % 1) BASE MOVEMENT REWARD
%     % Slightly reduced vs v2 so "moving" alone dominates less
%     % ========================================================
%     moveReward = 1.5 * tanh(8.0 * effectNorm);
% 
%     % ========================================================
%     % 2) DEAD-ZONE PENALTY
%     % Keep pressure against inactive behavior
%     % ========================================================
%     if effectNorm < 0.008
%         deadPenalty = -1.40;
%     elseif effectNorm < 0.018
%         deadPenalty = -0.45;
%     else
%         deadPenalty = 0;
%     end
% 
%     % ========================================================
%     % 3) ACTIVITY BONUS
%     % Reward moderate useful movement
%     % ========================================================
%     if effectNorm >= 0.02 && effectNorm <= 0.10
%         activityBonus = 0.15;
%     else
%         activityBonus = 0;
%     end
% 
%     % ========================================================
%     % 4) ACTION -> MOVEMENT DIRECTION BONUS
%     % Does commanded sign align with observed dq sign?
%     % ========================================================
%     activeMask = abs(a) > 0;
% 
%     if any(activeMask)
%         dqActive = dq(activeMask);
%         aActive  = a(activeMask);
% 
%         dirTerms = sign(aActive) .* signWithDeadzoneVec(dqActive, 0.004);
%         dirScore = mean(dirTerms);    % approx in [-1,1]
%     else
%         dirScore = 0;
%     end
% 
%     dirBonus = 0.36 * max(dirScore, 0);
% 
%     % ========================================================
%     % 5) WRONG-DIRECTION PENALTY
%     % Stronger than v2
%     % ========================================================
%     if effectNorm > 0.025 && dirScore < 0
%         wrongDirPenalty = -0.55 * abs(dirScore);
%     else
%         wrongDirPenalty = 0;
%     end
% 
%     % ========================================================
%     % 6) INTENTION TREND BONUS FROM q_ref
%     % q_ref is NOT a hard target, only an auxiliary trend signal
%     % ========================================================
%     refActiveMask = abs(dqRef) > 0.010;
% 
%     if any(refActiveMask)
%         dqIntent  = signWithDeadzoneVec(dq(refActiveMask), 0.004);
%         refIntent = signWithDeadzoneVec(dqRef(refActiveMask), 0.010);
% 
%         trendTerms = dqIntent .* refIntent;
%         trendScore = mean(trendTerms);   % in [-1,1]
%     else
%         trendScore = 0;
%     end
% 
%     intentionBonus = 0.30 * max(trendScore, 0);
% 
%     % ========================================================
%     % 7) CONTRADICTION PENALTY AGAINST INTENTION
%     % Stronger than v2
%     % ========================================================
%     if any(refActiveMask) && trendScore < 0 && effectNorm > 0.025
%         contradictionPenalty = -0.60 * abs(trendScore);
%     else
%         contradictionPenalty = 0;
%     end
% 
%     % ========================================================
%     % 8) ANTI-REPEAT PENALTY
%     % Penalize long streaks of exactly the same action
%     % ========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 6
%         repeatPenalty = -0.05 * min(repeatCount - 5, 12);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % ========================================================
%     % 9) SHORT-WINDOW ACTION DIVERSITY BONUS
%     % Encourage local action variety, but keep it small
%     % ========================================================
%     actionHistory = [actionHistory(2:end,:); action(:)'];
%     uniqueCount = size(unique(actionHistory, 'rows'), 1);
% 
%     if this.c > 8
%         diversityBonus = 0.05 * min(uniqueCount - 1, 4);
%     else
%         diversityBonus = 0;
%     end
% 
%     % ========================================================
%     % 10) OVERSHOOT PENALTY
%     % Discourage excessively large motion bursts
%     % ========================================================
%     if effectNorm > 0.16
%         overshootPenalty = -0.25 * (effectNorm - 0.16);
%     else
%         overshootPenalty = 0;
%     end
% 
%     % ========================================================
%     % 11) STABILITY BONUS
%     % Reward moderate, coherent, useful motion
%     % ========================================================
%     if effectNorm >= 0.025 && effectNorm <= 0.08 && dirScore > 0 && trendScore >= 0
%         stabilityBonus = 0.14;
%     else
%         stabilityBonus = 0;
%     end
% 
%     % ========================================================
%     % FINAL REWARD
%     % ========================================================
%     reward = moveReward ...
%            + deadPenalty ...
%            + activityBonus ...
%            + dirBonus ...
%            + wrongDirPenalty ...
%            + intentionBonus ...
%            + contradictionPenalty ...
%            + repeatPenalty ...
%            + diversityBonus ...
%            + overshootPenalty ...
%            + stabilityBonus;
% 
%     % Soft clipping
%     reward = max(min(reward, 6), -6);
% 
%     % ========================================================
%     % DIAGNOSTIC VECTOR
%     % ========================================================
%     rewardVector = [moveReward, ...
%                     deadPenalty, ...
%                     activityBonus, ...
%                     dirBonus, ...
%                     wrongDirPenalty, ...
%                     intentionBonus, ...
%                     contradictionPenalty, ...
%                     repeatPenalty, ...
%                     diversityBonus, ...
%                     overshootPenalty, ...
%                     stabilityBonus];
% 
%     % ========================================================
%     % UPDATE PERSISTENTS
%     % ========================================================
%     prevQ = q;
%     prevQRef = qRef;
%     prevAction = action;
% end
% 
% % ============================================================
% % Helper: get normalized q
% % ============================================================
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_intention_v3: No normalized q source found.');
%     end
% end
% 
% % ============================================================
% % Helper: get q_ref-like intention signal
% % ============================================================
% function qRef = getCurrentQRef(this)
%     if isprop(this, 'qRefLog') && ~isempty(this.qRefLog)
%         qRef = this.qRefLog(end,:)';
%     elseif isprop(this, 'flexConverted') && ~isempty(this.flexConverted)
%         qRef = this.flexConverted(end,:)';
%     else
%         error('reward_encoder_intention_v3: No qRef source found.');
%     end
% end
% 
% % ============================================================
% % Helper: sign with deadzone
% % ============================================================
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x >  thr) =  1;
%     s(x < -thr) = -1;
% end





% % % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 34 reward MEJORADA A VERSION 32 %%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%% REWARD POR ARTICULACION - DESCOMPENSACION A LA PEOR ARTICULACION %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % %
% % % %function [reward, rewardVector, action] = reward_encoder_intention_v3_jointBalanced(this, action)
% % ============================================================
% % Reward v3: encoder control + intention guidance + joint balance
% %
% % Based on reward_encoder_intention_v2.
% %
% % New goal:
% % - keep useful behavior from v2
% % - reduce dead-zone
% % - preserve direction consistency
% % - avoid collapse to repeated actions
% % - NEW: penalize worst-joint error
% % - NEW: penalize imbalance across joints
% %
% % q_ref is still used carefully:
% % - as intention/trend for direction
% % - and as an error reference only for joint-wise balancing
% % ============================================================
% 
%     persistent prevQ prevQRef prevAction repeatCount actionHistory
% 
%     % ========================================================
%     % RESET
%     % ========================================================
%     if isempty(prevQ) || this.c <= 1
%         q    = getCurrentQ(this);
%         qRef = getCurrentQRef(this);
% 
%         prevQ = q;
%         prevQRef = qRef;
%         prevAction = action;
%         repeatCount = 0;
%         actionHistory = zeros(6, numel(action));
% 
%         reward = 0;
%         rewardVector = zeros(1,13);
%         return;
%     end
% 
%     % ========================================================
%     % CURRENT STATE
%     % ========================================================
%     q    = getCurrentQ(this);
%     qRef = getCurrentQRef(this);
% 
%     dq    = q - prevQ;
%     dqRef = qRef - prevQRef;
% 
%     a = action(:);
%     effectNorm = norm(dq, 2);
% 
%     % Joint-wise error
%     err = abs(qRef - q);
%     meanJointError  = mean(err);
%     worstJointError = max(err);
%     imbalanceError  = std(err);
% 
%     % ========================================================
%     % 1) BASE MOVEMENT REWARD
%     % ========================================================
%     moveReward = 1.8 * tanh(8.0 * effectNorm);
% 
%     % ========================================================
%     % 2) DEAD-ZONE PENALTY
%     % ========================================================
%     if effectNorm < 0.008
%         deadPenalty = -1.40;
%     elseif effectNorm < 0.018
%         deadPenalty = -0.45;
%     else
%         deadPenalty = 0;
%     end
% 
%     % ========================================================
%     % 3) ACTIVITY BONUS
%     % ========================================================
%     if effectNorm >= 0.02 && effectNorm <= 0.10
%         activityBonus = 0.15;
%     else
%         activityBonus = 0;
%     end
% 
%     % ========================================================
%     % 4) ACTION -> MOVEMENT DIRECTION BONUS
%     % ========================================================
%     activeMask = abs(a) > 0;
% 
%     if any(activeMask)
%         dqActive = dq(activeMask);
%         aActive  = a(activeMask);
% 
%         dirTerms = sign(aActive) .* signWithDeadzoneVec(dqActive, 0.004);
%         dirScore = mean(dirTerms);
%     else
%         dirScore = 0;
%     end
% 
%     dirBonus = 0.30 * max(dirScore, 0);
% 
%     % ========================================================
%     % 5) WRONG-DIRECTION PENALTY
%     % ========================================================
%     if effectNorm > 0.025 && dirScore < 0
%         wrongDirPenalty = -0.45 * abs(dirScore);
%     else
%         wrongDirPenalty = 0;
%     end
% 
%     % ========================================================
%     % 6) INTENTION TREND BONUS FROM q_ref
%     % ========================================================
%     refActiveMask = abs(dqRef) > 0.010;
% 
%     if any(refActiveMask)
%         dqIntent  = signWithDeadzoneVec(dq(refActiveMask), 0.004);
%         refIntent = signWithDeadzoneVec(dqRef(refActiveMask), 0.010);
% 
%         trendTerms = dqIntent .* refIntent;
%         trendScore = mean(trendTerms);
%     else
%         trendScore = 0;
%     end
% 
%     intentionBonus = 0.25 * max(trendScore, 0);
% 
%     % ========================================================
%     % 7) CONTRADICTION PENALTY AGAINST INTENTION
%     % ========================================================
%     if any(refActiveMask) && trendScore < 0 && effectNorm > 0.025
%         contradictionPenalty = -0.50 * abs(trendScore);
%     else
%         contradictionPenalty = 0;
%     end
% 
%     % ========================================================
%     % 8) ANTI-REPEAT PENALTY
%     % ========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 6
%         repeatPenalty = -0.05 * min(repeatCount - 5, 12);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % ========================================================
%     % 9) SHORT-WINDOW ACTION DIVERSITY BONUS
%     % ========================================================
%     actionHistory = [actionHistory(2:end,:); action(:)'];
%     uniqueCount = size(unique(actionHistory, 'rows'), 1);
% 
%     if this.c > 8
%         diversityBonus = 0.05 * min(uniqueCount - 1, 4);
%     else
%         diversityBonus = 0;
%     end
% 
%     % ========================================================
%     % 10) OVERSHOOT PENALTY
%     % ========================================================
%     if effectNorm > 0.16
%         overshootPenalty = -0.25 * (effectNorm - 0.16);
%     else
%         overshootPenalty = 0;
%     end
% 
%     % ========================================================
%     % 11) STABILITY BONUS
%     % ========================================================
%     if effectNorm >= 0.025 && effectNorm <= 0.08 && dirScore > 0 && trendScore >= 0
%         stabilityBonus = 0.14;
%     else
%         stabilityBonus = 0;
%     end
% 
%     % ========================================================
%     % 12) NEW: WORST-JOINT ERROR PENALTY
%     % Penalizes the joint with the largest error.
%     % This directly attacks the Motor 2 problem.
%     % ========================================================
%     worstJointPenalty = -0.45 * worstJointError;
% 
%     % ========================================================
%     % 13) NEW: JOINT IMBALANCE PENALTY
%     % Penalizes uneven error distribution across joints.
%     % ========================================================
%     imbalancePenalty = -0.25 * imbalanceError;
% 
%     % ========================================================
%     % FINAL REWARD
%     % ========================================================
%     reward = moveReward ...
%            + deadPenalty ...
%            + activityBonus ...
%            + dirBonus ...
%            + wrongDirPenalty ...
%            + intentionBonus ...
%            + contradictionPenalty ...
%            + repeatPenalty ...
%            + diversityBonus ...
%            + overshootPenalty ...
%            + stabilityBonus ...
%            + worstJointPenalty ...
%            + imbalancePenalty;
% 
%     reward = max(min(reward, 6), -6);
% 
%     rewardVector = [moveReward, ...
%                     deadPenalty, ...
%                     activityBonus, ...
%                     dirBonus, ...
%                     wrongDirPenalty, ...
%                     intentionBonus, ...
%                     contradictionPenalty, ...
%                     repeatPenalty, ...
%                     diversityBonus, ...
%                     overshootPenalty, ...
%                     stabilityBonus, ...
%                     worstJointPenalty, ...
%                     imbalancePenalty];
% 
%     % ========================================================
%     % UPDATE
%     % ========================================================
%     prevQ = q;
%     prevQRef = qRef;
%     prevAction = action;
% end
% 
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_intention_v3_jointBalanced: No normalized q source found.');
%     end
% end
% 
% function qRef = getCurrentQRef(this)
%     if isprop(this, 'qRefLog') && ~isempty(this.qRefLog)
%         qRef = this.qRefLog(end,:)';
%     elseif isprop(this, 'flexConverted') && ~isempty(this.flexConverted)
%         qRef = this.flexConverted(end,:)';
%     else
%         error('reward_encoder_intention_v3_jointBalanced: No qRef source found.');
%     end
% end
% 
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x > thr)  = 1;
%     s(x < -thr) = -1;
% end




% % % % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%% VERSION 35 reward MEJORADA A VERSION 32 sin tanta penalizacion%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % % % % % % % % % %%%%%%%%%%%%%%%%%%%%%%%% REWARD POR ARTICULACION - DESCOMPENSACION A LA PEOR ARTICULACION %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % % % % % % % % % % % % %
% % % %function [reward, rewardVector, action] = reward_encoder_intention_v3_softJoint(this, action)
% % Reward v3 soft:
% % v2 + penalización suave por peor articulación y desbalance.
% % q_ref se usa como tendencia/intención y como referencia suave para balance articular.
% 
%     persistent prevQ prevQRef prevAction repeatCount actionHistory
% 
%     if isempty(prevQ) || this.c <= 1
%         q    = getCurrentQ(this);
%         qRef = getCurrentQRef(this);
% 
%         prevQ = q;
%         prevQRef = qRef;
%         prevAction = action;
%         repeatCount = 0;
%         actionHistory = zeros(6, numel(action));
% 
%         reward = 0;
%         rewardVector = zeros(1,13);
%         return;
%     end
% 
%     q    = getCurrentQ(this);
%     qRef = getCurrentQRef(this);
% 
%     dq    = q - prevQ;
%     dqRef = qRef - prevQRef;
% 
%     a = action(:);
%     effectNorm = norm(dq, 2);
% 
%     % ========================================================
%     % Error articular suave
%     % ========================================================
%     err = abs(qRef - q);
%     worstJointError = max(err);
%     imbalanceError  = std(err);
% 
%     % ========================================================
%     % 1) Movimiento base
%     % ========================================================
%     moveReward = 1.8 * tanh(8.0 * effectNorm);
% 
%     % ========================================================
%     % 2) Dead-zone
%     % ========================================================
%     if effectNorm < 0.008
%         deadPenalty = -1.40;
%     elseif effectNorm < 0.018
%         deadPenalty = -0.45;
%     else
%         deadPenalty = 0;
%     end
% 
%     % ========================================================
%     % 3) Bono de actividad moderada
%     % ========================================================
%     if effectNorm >= 0.02 && effectNorm <= 0.10
%         activityBonus = 0.15;
%     else
%         activityBonus = 0;
%     end
% 
%     % ========================================================
%     % 4) Dirección acción -> movimiento
%     % ========================================================
%     activeMask = abs(a) > 0;
% 
%     if any(activeMask)
%         dqActive = dq(activeMask);
%         aActive  = a(activeMask);
% 
%         dirTerms = sign(aActive) .* signWithDeadzoneVec(dqActive, 0.004);
%         dirScore = mean(dirTerms);
%     else
%         dirScore = 0;
%     end
% 
%     dirBonus = 0.30 * max(dirScore, 0);
% 
%     % ========================================================
%     % 5) Penalización dirección incorrecta
%     % ========================================================
%     if effectNorm > 0.025 && dirScore < 0
%         wrongDirPenalty = -0.45 * abs(dirScore);
%     else
%         wrongDirPenalty = 0;
%     end
% 
%     % ========================================================
%     % 6) Intención desde tendencia q_ref
%     % ========================================================
%     refActiveMask = abs(dqRef) > 0.010;
% 
%     if any(refActiveMask)
%         dqIntent  = signWithDeadzoneVec(dq(refActiveMask), 0.004);
%         refIntent = signWithDeadzoneVec(dqRef(refActiveMask), 0.010);
% 
%         trendTerms = dqIntent .* refIntent;
%         trendScore = mean(trendTerms);
%     else
%         trendScore = 0;
%     end
% 
%     intentionBonus = 0.25 * max(trendScore, 0);
% 
%     % ========================================================
%     % 7) Penalización contradicción contra intención
%     % ========================================================
%     if any(refActiveMask) && trendScore < 0 && effectNorm > 0.025
%         contradictionPenalty = -0.50 * abs(trendScore);
%     else
%         contradictionPenalty = 0;
%     end
% 
%     % ========================================================
%     % 8) Anti-repeat
%     % ========================================================
%     if isequal(action, prevAction)
%         repeatCount = repeatCount + 1;
%     else
%         repeatCount = 0;
%     end
% 
%     if repeatCount >= 6
%         repeatPenalty = -0.05 * min(repeatCount - 5, 12);
%     else
%         repeatPenalty = 0;
%     end
% 
%     % ========================================================
%     % 9) Diversidad local
%     % ========================================================
%     actionHistory = [actionHistory(2:end,:); action(:)'];
%     uniqueCount = size(unique(actionHistory, 'rows'), 1);
% 
%     if this.c > 8
%         diversityBonus = 0.05 * min(uniqueCount - 1, 4);
%     else
%         diversityBonus = 0;
%     end
% 
%     % ========================================================
%     % 10) Overshoot por movimiento excesivo
%     % ========================================================
%     if effectNorm > 0.16
%         overshootPenalty = -0.25 * (effectNorm - 0.16);
%     else
%         overshootPenalty = 0;
%     end
% 
%     % ========================================================
%     % 11) Stability bonus
%     % ========================================================
%     if effectNorm >= 0.025 && effectNorm <= 0.08 && dirScore > 0 && trendScore >= 0
%         stabilityBonus = 0.14;
%     else
%         stabilityBonus = 0;
%     end
% 
%     % ========================================================
%     % 12) NUEVO: penalización suave por peor articulación
%     % Solo se activa si el peor error supera 0.40.
%     % ========================================================
%     if worstJointError > 0.40
%         worstJointPenalty = -0.25 * (worstJointError - 0.40);
%     else
%         worstJointPenalty = 0;
%     end
% 
%     % ========================================================
%     % 13) NUEVO: penalización suave por desbalance
%     % Peso bajo para no romper la reward v2.
%     % ========================================================
%     imbalancePenalty = -0.08 * imbalanceError;
% 
%     % ========================================================
%     % Reward final
%     % ========================================================
%     reward = moveReward ...
%            + deadPenalty ...
%            + activityBonus ...
%            + dirBonus ...
%            + wrongDirPenalty ...
%            + intentionBonus ...
%            + contradictionPenalty ...
%            + repeatPenalty ...
%            + diversityBonus ...
%            + overshootPenalty ...
%            + stabilityBonus ...
%            + worstJointPenalty ...
%            + imbalancePenalty;
% 
%     reward = max(min(reward, 6), -6);
% 
%     rewardVector = [moveReward, ...
%                     deadPenalty, ...
%                     activityBonus, ...
%                     dirBonus, ...
%                     wrongDirPenalty, ...
%                     intentionBonus, ...
%                     contradictionPenalty, ...
%                     repeatPenalty, ...
%                     diversityBonus, ...
%                     overshootPenalty, ...
%                     stabilityBonus, ...
%                     worstJointPenalty, ...
%                     imbalancePenalty];
% 
%     prevQ = q;
%     prevQRef = qRef;
%     prevAction = action;
% end
% 
% function q = getCurrentQ(this)
%     if isprop(this, 'adjustEnc') && ~isempty(this.adjustEnc)
%         q = this.adjustEnc(end,:)';
%     elseif isprop(this, 'qLog') && ~isempty(this.qLog)
%         q = this.qLog(end,:)';
%     else
%         error('reward_encoder_intention_v3_softJoint: No normalized q source found.');
%     end
% end
% 
% function qRef = getCurrentQRef(this)
%     if isprop(this, 'qRefLog') && ~isempty(this.qRefLog)
%         qRef = this.qRefLog(end,:)';
%     elseif isprop(this, 'flexConverted') && ~isempty(this.flexConverted)
%         qRef = this.flexConverted(end,:)';
%     else
%         error('reward_encoder_intention_v3_softJoint: No qRef source found.');
%     end
% end
% 
% function s = signWithDeadzoneVec(x, thr)
%     s = zeros(size(x));
%     s(x > thr)  = 1;
%     s(x < -thr) = -1;
% end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%% q_ref alineado con offset y ganacia %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = reward_intention_guided_v1(this, action)
% % Reward híbrida para prótesis mioeléctrica
% % No fuerza tracking exacto q ~= q_ref.
% % Premia movimiento útil, dirección coherente, estabilidad y evita dead-zone.
% 
%     %% ===== Variables actuales =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     if this.c <= 1 || any(isnan(this.qLog(max(1,this.c-1),:)))
%     dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     %% ===== Error actual =====
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     %% ===== Progreso respecto al step anterior =====
%     if this.c <= 1 || all(isnan(this.errNormLog))
%         prevErrNorm = norm(e);
%     else
%         prevErrNorm = this.errNormLog(max(1,this.c-1));
%         if isnan(prevErrNorm)
%             prevErrNorm = norm(e);
%         end
%     end
% 
%     currErrNorm = norm(e);
%     progress = prevErrNorm - currErrNorm;
% 
%     %% ===== Dirección deseada aproximada =====
%     % Si q está por debajo de q_ref, debería aumentar.
%     % Si q está por encima de q_ref, debería disminuir.
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     directionAgree = (desiredDir == actualDir) & (actualDir ~= 0);
% 
%     directionScore = mean(double(directionAgree));
% 
%     %% ===== Movimiento útil =====
%     movement = norm(dq);
% 
%     %% ===== Penalización dead-zone =====
%     deadZone = movement < 1e-4;
% 
%     %% ===== Penalización por error suave, no dominante =====
%     % Huber para no castigar demasiado errores grandes
%     delta = 0.15;
%     huber = zeros(size(absErr));
% 
%     small = absErr <= delta;
%     large = absErr > delta;
% 
%     huber(small) = 0.5 * absErr(small).^2;
%     huber(large) = delta * (absErr(large) - 0.5 * delta);
% 
%     trackingSoftPenalty = mean(huber);
% 
%     %% ===== Penalización de acción excesiva =====
%     actionEffort = mean(abs(action));
% 
%     %% ===== Penalización por oscilación =====
%     if this.c <= 2 || size(this.dqLog,1) < this.c-1 || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus near/success =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward total =====
%     reward = ...
%         + 2.00 * progress ...
%         + 0.80 * directionScore ...
%         + 0.40 * movement ...
%         + 0.50 * nearBonus ...
%         + 1.00 * successBonus ...
%         - 0.60 * trackingSoftPenalty ...
%         - 0.10 * actionEffort ...
%         - 0.30 * oscPenalty ...
%         - 0.80 * double(deadZone);
% 
%     %% ===== Clipping para estabilidad DDQN =====
%     reward = max(min(reward, 2.0), -2.0);
% 
%     %% ===== Reward vector por motor =====
%     rewardVector = ...
%         + 0.50 * double(directionAgree) ...
%         - 0.20 * huber ...
%         - 0.05 * abs(action);
% 
%     %% ===== Info debug =====
%     info.progress = progress;
%     info.directionScore = directionScore;
%     info.movement = movement;
%     info.trackingSoftPenalty = trackingSoftPenalty;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% 
%     %% ===== Actualizar prevQ =====
%     %this.prevQ = q;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%% q_ref alineado con offset y ganacia modificaciones %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = reward_intention_guided_v2(this, action)
% % Reward v2: premia solo movimiento que reduce el error.
% % Usa q_ref como guía débil, no como tracking rígido.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Dirección correcta =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal =====
%     reward = ...
%         + 4.0 * max(dErr,0) ...
%         - 3.0 * max(-dErr,0) ...
%         + 1.0 * agreement ...
%         - 1.0 * wrongDirection ...
%         + 0.4 * nearBonus ...
%         + 0.8 * successBonus ...
%         - 0.4 * effort ...
%         - 0.4 * oscPenalty ...
%         - 0.5 * double(deadZone);
% 
%     reward = max(min(reward, 2.0), -2.0);
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.5 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.05 * abs(action);
% 
%     %% ===== Info =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%% q_ref alineado con offset y ganacia modificaciones en dead zone %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = reward_intention_guided_v3(this, action)
% % Reward v3: mejora incremental + dirección + anti dead-zone.
% % Usa q_ref como guía débil, no como tracking rígido.
% 
%     %% Estado actual
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% dErr: mejora del error
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
% 
%     %% dq: movimiento real
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% Dirección
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% Penalizaciones
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% Bonus de cercanía
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
%     improveBonus = double(dErr > 0);
% 
%     %% Reward principal
%     reward = ...
%         + 4.0 * max(dErr,0) ...
%         - 3.0 * max(-dErr,0) ...
%         + 2.0 * agreement ...
%         - 1.0 * wrongDirection ...
%         + 0.5 * improveBonus ...
%         + 0.4 * nearBonus ...
%         + 0.8 * successBonus ...
%         - 0.2 * effort ...
%         - 0.4 * oscPenalty ...
%         - 1.0 * double(deadZone);
% 
%     %% Clipping para estabilidad DDQN
%     reward = max(min(reward, 2.5), -2.5);
% 
%     %% Reward individual por motor
%     rewardVector = ...
%         + 0.7 * double(agreementVec) ...
%         - 0.5 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.03 * abs(action);
% 
%     %% Info
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.improveBonus = improveBonus;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%% q_ref alineado con offset y ganacia pequenas modificaciones %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = reward_intention_guided_v2(this, action)
% % Reward v2: premia solo movimiento que reduce el error.
% % Usa q_ref como guía débil, no como tracking rígido.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Dirección correcta =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
%     rProgress = ...
%         + 4.0 * max(dErr,0) ...
%         - 3.0 * max(-dErr,0);
% 
%     rAgreement = +1.0 * agreement;
% 
%     rWrongDirection = -1.0 * wrongDirection;
% 
%     rNear = +0.4 * nearBonus;
% 
%     rSuccess = +0.8 * successBonus;
% 
%     rEffort = -0.4 * effort;
% 
%     rOscillation = -0.4 * oscPenalty;
% 
%     rDeadZone = -0.7 * double(deadZone);
% 
%     rewardRaw = rProgress + rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.5 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.05 * abs(action);
% 
%     %% ===== Info =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% 
%     % Componentes de recompensa
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%       BALACED REWARD                %%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%    
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.2: intention-guided con bonuses condicionados a mejora.
% % q_ref se usa como guía débil, no como trayectoria estricta.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Dirección correcta =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
%     rProgress = ...
%         + 4.0 * max(dErr,0) ...
%         - 3.0 * max(-dErr,0);
% 
%     rAgreement = +1.0 * agreement;
% 
%     rWrongDirection = -1.0 * wrongDirection;
% 
%     % Cambio clave v2.2:
%     % Antes: siempre se premiaba near/success.
%     % Ahora: solo se premia si además hay mejora real.
%     rNear = +0.2 * nearBonus * double(improved);
% 
%     rSuccess = +0.5 * successBonus * double(improved);
% 
%     rEffort = -0.4 * effort;
% 
%     rOscillation = -0.4 * oscPenalty;
% 
%     rDeadZone = -0.7 * double(deadZone);
% 
%     rewardRaw = rProgress + rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.5 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.05 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.improved = improved;
% 
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%% REWARD CON ADECUACIONES A BALANCED REWARD %%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.3: progreso dominante + penalizaciones suavizadas.
% % q_ref se usa como guía débil, no como trayectoria estricta.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Dirección correcta =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
%     % Cambio clave v2.3:
%     % Se aumenta el peso de la mejora positiva
%     % y se reduce el castigo por empeoramiento.
%     rProgress = ...
%         + 6.0 * max(dErr,0) ...
%         - 2.0 * max(-dErr,0);
% 
%     rAgreement = +1.0 * agreement;
% 
%     % Castigo suavizado: antes -1.0
%     rWrongDirection = -0.6 * wrongDirection;
% 
%     % Bonuses siguen condicionados a mejora real
%     rNear = +0.2 * nearBonus * double(improved);
% 
%     rSuccess = +0.5 * successBonus * double(improved);
% 
%     % Penalización de esfuerzo suavizada: antes -0.4
%     rEffort = -0.2 * effort;
% 
%     % Penalización de oscilación suavizada: antes -0.4
%     rOscillation = -0.3 * oscPenalty;
% 
%     % Penalización de dead-zone suavizada: antes -0.7
%     rDeadZone = -0.5 * double(deadZone);
% 
%     rewardRaw = rProgress + rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.5 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.05 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.improved = improved;
% 
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%% REWARD 2.4 PREMIA SI dErr > 0 y penaliza con poco si dErr < 0 %%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%% SE AUMENTA OSCILACION %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.4: movimiento útil + progreso.
% % q_ref se usa como guía débil, no como trayectoria estricta.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Movimiento útil =====
%     movementThr = 0.01;   % evita premiar ruido o microcambios
%     usefulMove = movement > movementThr;
%     improved   = dErr > 0;
% 
%     %% ===== Dirección correcta =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
% 
%     % Progreso solo cuenta fuerte si hubo movimiento útil.
%     rProgress = ...
%         + 7.0 * max(dErr,0) * double(usefulMove) ...
%         - 2.0 * max(-dErr,0) * double(usefulMove);
% 
%     % Pequeño castigo si no se mueve.
%     rNoMove = -0.4 * double(~usefulMove);
% 
%     rAgreement = +1.0 * agreement;
% 
%     rWrongDirection = -0.5 * wrongDirection;
% 
%     % Bonuses condicionados a mejora y movimiento útil.
%     rNear = +0.2 * nearBonus * double(improved) * double(usefulMove);
% 
%     rSuccess = +0.5 * successBonus * double(improved) * double(usefulMove);
% 
%     rEffort = -0.15 * effort;
% 
%     rOscillation = -0.25 * oscPenalty;
% 
%     rDeadZone = -0.4 * double(deadZone);
% 
%     rewardRaw = rProgress + rNoMove + rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.4 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.03 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% 
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  
% %%%%%%%%%%%%%%%%%%%%%%%usefulProgress = usefulMove && improved && agreement > wrongDirection;%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.5: progreso útil + dirección global correcta.
% % q_ref se usa como guía débil, no como trayectoria estricta.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Movimiento útil =====
%     movementThr = 0.01;
%     usefulMove = movement > movementThr;
% 
%     %% ===== Dirección correcta =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     directionGood = agreement > wrongDirection;
% 
%     usefulProgress = usefulMove && improved && directionGood;
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
% 
%     % Progreso fuerte solo si el movimiento es útil y direccionalmente correcto.
%     rProgress = ...
%         + 8.0 * max(dErr,0) * double(usefulProgress) ...
%         - 2.0 * max(-dErr,0) * double(usefulMove);
% 
%     % Castigo por moverse sin dirección útil.
%     rBadMove = -0.3 * double(usefulMove && ~directionGood);
% 
%     % Castigo por no moverse.
%     rNoMove = -0.4 * double(~usefulMove);
% 
%     rAgreement = +1.2 * agreement;
% 
%     rWrongDirection = -0.6 * wrongDirection;
% 
%     % Bonuses solo si hay progreso útil.
%     rNear = +0.2 * nearBonus * double(usefulProgress);
% 
%     rSuccess = +0.5 * successBonus * double(usefulProgress);
% 
%     rEffort = -0.12 * effort;
% 
%     rOscillation = -0.25 * oscPenalty;
% 
%     rDeadZone = -0.4 * double(deadZone);
% 
%     rewardRaw = rProgress + rBadMove + rNoMove + ...
%                 rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + ...
%                 rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.4 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.03 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
%     info.directionGood = directionGood;
%     info.usefulProgress = usefulProgress;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% 
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%% reward 2.5 ligeros ajustes en v2.4 %%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.4b: movimiento útil + progreso reforzado.
% % q_ref se usa como guía débil, no como trayectoria estricta.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Movimiento útil =====
%     movementThr = 0.01;
%     usefulMove = movement > movementThr;
% 
%     %% ===== Dirección =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
% 
%     % Progreso reforzado sin filtro directionGood.
%     rProgress = ...
%         + 8.0 * max(dErr,0) * double(usefulMove) ...
%         - 3.0 * max(-dErr,0) * double(usefulMove);
% 
%     % Castigo si no hay movimiento útil.
%     rNoMove = -0.3 * double(~usefulMove);
% 
%     % Dirección como guía suave, no como filtro duro.
%     rAgreement = +0.8 * agreement;
% 
%     rWrongDirection = -0.4 * wrongDirection;
% 
%     % Bonuses solo si hay mejora y movimiento útil.
%     rNear = +0.2 * nearBonus * double(improved) * double(usefulMove);
% 
%     rSuccess = +0.5 * successBonus * double(improved) * double(usefulMove);
% 
%     rEffort = -0.12 * effort;
% 
%     rOscillation = -0.25 * oscPenalty;
% 
%     rDeadZone = -0.4 * double(deadZone);
% 
%     rewardRaw = rProgress + rNoMove + ...
%                 rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + ...
%                 rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.4 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.03 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% 
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%% reward v2.4 %%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.4: movimiento útil + progreso.
% % q_ref se usa como guía débil, no como trayectoria estricta.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Movimiento útil =====
%     movementThr = 0.01;
%     usefulMove = movement > movementThr;
% 
%     %% ===== Dirección =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
%     rProgress = ...
%         + 7.0 * max(dErr,0) * double(usefulMove) ...
%         - 2.0 * max(-dErr,0) * double(usefulMove);
% 
%     rNoMove = -0.4 * double(~usefulMove);
% 
%     rAgreement = +1.0 * agreement;
% 
%     rWrongDirection = -0.5 * wrongDirection;
% 
%     rNear = +0.2 * nearBonus * double(improved) * double(usefulMove);
% 
%     rSuccess = +0.5 * successBonus * double(improved) * double(usefulMove);
% 
%     rEffort = -0.15 * effort;
% 
%     rOscillation = -0.25 * oscPenalty;
% 
%     rDeadZone = -0.4 * double(deadZone);
% 
%     rewardRaw = rProgress + rNoMove + rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.4 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.03 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% 
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%% reward v2.4 suave %%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.4: movimiento útil + progreso.
% % q_ref se usa como guía débil, no como trayectoria estricta.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     currErrNorm = norm(e);
%     absErr = abs(e);
% 
%     %% ===== dErr: mejora del error =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% ===== dq: movimiento real =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
% 
%     %% ===== Movimiento útil =====
%     movementThr = 0.01;
%     usefulMove = movement > movementThr;
% 
%     %% ===== Dirección =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Bonus de cercanía =====
%     nearThr = 0.30;
%     successThr = 0.20;
% 
%     nearBonus = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
% 
%     %% ===== Reward principal descompuesta =====
%     rProgress = +9.0 * max(dErr,0) * usefulMove ...
%             -2.5 * max(-dErr,0) * usefulMove;
% 
%     rNoMove = -0.4 * double(~usefulMove);
% 
%     rAgreement = +1.0 * agreement;
% 
%     rWrongDirection = -0.35 * wrongDirection;
% 
%     rNear = +0.2 * nearBonus * double(improved) * double(usefulMove);
% 
%     rSuccess = +0.5 * successBonus * double(improved) * double(usefulMove);
% 
%     rEffort = -0.15 * effort;
% 
%     rOscillation = -0.25 * oscPenalty;
% 
%     rDeadZone = -0.4 * double(deadZone);
% 
%     rewardRaw = rProgress + rNoMove + rAgreement + rWrongDirection + ...
%                 rNear + rSuccess + rEffort + rOscillation + rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
% 
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.5 * double(agreementVec) ...
%         - 0.4 * double(wrongVec) ...
%         - 0.1 * absErr ...
%         - 0.03 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
% 
%     info.rProgress = rProgress;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%% reward 2.5 %%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.5: progreso + distancia absoluta + permanencia cerca.
% % Objetivo:
% %   - No solo acercarse a q_ref_pred.
% %   - También permanecer cerca cuando ya llegó.
% %
% % Usa this.flexConverted como q_ref.
% % IMPORTANTE: en step.m ya estamos forzando:
% % this.flexConverted = q_ref_pred
% % por tanto esta reward usa q_ref_pred.
% 
%     %% ===== Estado actual =====
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% ===== Error anterior =====
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% ===== Movimiento real dq =====
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     movementThr = 0.01;
%     usefulMove = movement > movementThr;
% 
%     %% ===== Dirección deseada vs dirección real =====
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% ===== Penalizaciones de acción/dinámica =====
%     effort = mean(abs(action));
%     deadZone = movement < 1e-4;
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     %% ===== Zonas de cercanía =====
%     nearThr    = 0.30;
%     successThr = 0.20;
%     tightThr   = 0.12;
% 
%     nearBonus    = double(all(absErr < nearThr));
%     successBonus = double(all(absErr < successThr));
%     tightBonus   = double(all(absErr < tightThr));
% 
%     %% ===== Persistencia / permanencia cerca =====
%     if this.c <= 1 || isempty(this.nearSuccessLog) || isnan(this.nearSuccessLog(max(1,this.c-1)))
%         wasNear = false;
%     else
%         wasNear = logical(this.nearSuccessLog(this.c-1));
%     end
% 
%     isNear = logical(nearBonus);
% 
%     stayedNear = wasNear && isNear;
%     leftNear   = wasNear && ~isNear;
% 
%     %% =========================================================
%     % Reward components v2.5
%     %% =========================================================
% 
%     % 1) Progreso local: se mantiene, pero menos dominante que en v2.4
%     rProgress = ...
%         + 4.0 * max(dErr,0) * double(usefulMove) ...
%         - 2.5 * max(-dErr,0) * double(usefulMove);
% 
%     % 2) Distancia absoluta: nuevo componente clave
%     % Mientras más cerca, mayor recompensa.
%     % currErrNorm puede llegar hasta 2 aprox. para 4 DOF normalizados.
%     rDistance = -0.45 * currErrNorm;
% 
%     % 3) Cercanía continua: se cobra cada step, no solo si improved.
%     rNear = +0.60 * nearBonus;
% 
%     rSuccess = +1.20 * successBonus;
% 
%     rTight = +1.80 * tightBonus;
% 
%     % 4) Permanencia: si ya estaba cerca y se mantiene cerca, se premia.
%     rStayNear = +0.60 * double(stayedNear);
% 
%     % 5) Salida de zona cercana: penalización fuerte.
%     rLeaveNear = -1.00 * double(leftNear);
% 
%     % 6) Dirección: útil, pero no debe dominar sobre estar cerca.
%     rAgreement = +0.50 * agreement;
% 
%     rWrongDirection = -0.60 * wrongDirection;
% 
%     % 7) Penalización por no moverse cuando está lejos.
%     % Si está lejos y no se mueve, castigar.
%     farFromTarget = currErrNorm > 0.45;
%     rNoMoveFar = -0.35 * double(~usefulMove && farFromTarget);
% 
%     % 8) Esfuerzo y oscilación moderados
%     rEffort = -0.10 * effort;
% 
%     rOscillation = -0.20 * oscPenalty;
% 
%     rDeadZone = -0.25 * double(deadZone && farFromTarget);
% 
%     %% ===== Reward total =====
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rLeaveNear + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNoMoveFar + ...
%         rEffort + ...
%         rOscillation + ...
%         rDeadZone;
% 
%     %% ===== Clipping =====
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% ===== Reward individual por motor =====
%     rewardVector = ...
%         + 0.4 * double(agreementVec) ...
%         - 0.4 * double(wrongVec) ...
%         - 0.3 * absErr ...
%         - 0.02 * abs(action);
% 
%     %% ===== Info para logs =====
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
% 
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.tightBonus = tightBonus;
%     info.stayedNear = stayedNear;
%     info.leftNear = leftNear;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rLeaveNear = rLeaveNear;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNoMoveFar = rNoMoveFar;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%% reward stay 2.6 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.6: acercarse + quedarse cerca.
% % Usa q_ref_pred porque step.m hace: this.flexConverted = q_ref_pred.
% 
%     %% Estado actual
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% Error anterior
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% Movimiento real
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     usefulMove = movement > 0.01;
% 
%     %% Dirección
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% Zonas de cercanía
%     nearThr    = 0.30;
%     successThr = 0.20;
%     tightThr   = 0.12;
% 
%     nearBonus    = double(currErrNorm < nearThr);
%     successBonus = double(currErrNorm < successThr);
%     tightBonus   = double(currErrNorm < tightThr);
% 
%     %% Permanencia
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevWasNear = false;
%         prevWasSuccess = false;
%     else
%         prevErr = this.errNormLog(this.c-1);
%         prevWasNear = prevErr < nearThr;
%         prevWasSuccess = prevErr < successThr;
%     end
% 
%     isNear = currErrNorm < nearThr;
%     isSuccess = currErrNorm < successThr;
% 
%     stayedNear = prevWasNear && isNear;
%     stayedSuccess = prevWasSuccess && isSuccess;
% 
%     leftNear = prevWasNear && ~isNear;
%     leftSuccess = prevWasSuccess && ~isSuccess;
% 
%     %% Penalizaciones
%     effort = mean(abs(action));
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     deadZone = movement < 1e-4;
%     farFromTarget = currErrNorm > 0.45;
% 
%     %% Reward v2.6
% 
%     % 1) Progreso local: importante, pero ya no dominante
%     rProgress = ...
%         + 3.5 * max(dErr,0) * double(usefulMove) ...
%         - 2.5 * max(-dErr,0) * double(usefulMove);
% 
%     % 2) Distancia absoluta: castiga estar lejos
%     rDistance = -0.55 * currErrNorm;
% 
%     % 3) Dirección útil
%     rAgreement = +0.45 * agreement;
%     rWrongDirection = -0.65 * wrongDirection;
% 
%     % 4) Bonus por estar cerca, cada step
%     rNear    = +0.80 * nearBonus;
%     rSuccess = +1.40 * successBonus;
%     rTight   = +2.00 * tightBonus;
% 
%     % 5) Permanencia explícita
%     rStayNear    = +0.70 * double(stayedNear);
%     rStaySuccess = +1.00 * double(stayedSuccess);
% 
%     % 6) Penalización por salir de zona buena
%     rLeaveNear    = -1.20 * double(leftNear);
%     rLeaveSuccess = -1.50 * double(leftSuccess);
% 
%     % 7) Penalizar no moverse si está lejos
%     rNoMoveFar = -0.35 * double(~usefulMove && farFromTarget);
% 
%     % 8) Penalizaciones suaves
%     rEffort = -0.08 * effort;
%     rOscillation = -0.20 * oscPenalty;
%     rDeadZone = -0.25 * double(deadZone && farFromTarget);
% 
%     %% Total
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rStaySuccess + ...
%         rLeaveNear + ...
%         rLeaveSuccess + ...
%         rNoMoveFar + ...
%         rEffort + ...
%         rOscillation + ...
%         rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% Reward individual por motor
%     rewardVector = ...
%         + 0.35 * double(agreementVec) ...
%         - 0.45 * double(wrongVec) ...
%         - 0.35 * absErr ...
%         - 0.02 * abs(action);
% 
%     %% Info logs
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
% 
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
% 
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.tightBonus = tightBonus;
% 
%     info.stayedNear = stayedNear;
%     info.stayedSuccess = stayedSuccess;
%     info.leftNear = leftNear;
%     info.leftSuccess = leftSuccess;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rStaySuccess = rStaySuccess;
%     info.rLeaveNear = rLeaveNear;
%     info.rLeaveSuccess = rLeaveSuccess;
%     info.rNoMoveFar = rNoMoveFar;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end


% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%% reward stay 2.6.1 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.6.1: acercarse + quedarse cerca.
% %
% % Cambio principal respecto a v2.6:
% %   - near/success/tight se calculan con meanAbsErr,
% %     no con norm(e).
% %
% % Razón:
% %   norm(e) en 4 DOF es demasiado estricto.
% %   meanAbsErr está alineado con MAD, FinalMeanAbsErr y SuccessRate.
% %
% % Usa q_ref_pred porque step.m hace:
% %   this.flexConverted = q_ref_pred
% 
%     %% =========================================================
%     % Estado actual
%     %% =========================================================
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% =========================================================
%     % Error anterior
%     %% =========================================================
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% =========================================================
%     % Movimiento real
%     %% =========================================================
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     usefulMove = movement > 0.01;
% 
%     %% =========================================================
%     % Dirección deseada vs dirección real
%     %% =========================================================
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% =========================================================
%     % Zonas de cercanía usando meanAbsErr
%     %% =========================================================
%     nearThrMean    = 0.30;
%     successThrMean = 0.20;
%     tightThrMean   = 0.12;
% 
%     nearBonus    = double(meanAbsErr < nearThrMean);
%     successBonus = double(meanAbsErr < successThrMean);
%     tightBonus   = double(meanAbsErr < tightThrMean);
% 
%     %% =========================================================
%     % Permanencia cerca usando meanAbsErr previo
%     %% =========================================================
%     if this.c <= 1 || isempty(this.meanDistLog) || isnan(this.meanDistLog(max(1,this.c-1)))
%         prevMeanAbsErr = meanAbsErr;
%     else
%         prevMeanAbsErr = this.meanDistLog(this.c-1);
%     end
% 
%     prevWasNear    = prevMeanAbsErr < nearThrMean;
%     prevWasSuccess = prevMeanAbsErr < successThrMean;
% 
%     isNear    = meanAbsErr < nearThrMean;
%     isSuccess = meanAbsErr < successThrMean;
% 
%     stayedNear    = prevWasNear && isNear;
%     stayedSuccess = prevWasSuccess && isSuccess;
% 
%     leftNear    = prevWasNear && ~isNear;
%     leftSuccess = prevWasSuccess && ~isSuccess;
% 
%     %% =========================================================
%     % Penalizaciones
%     %% =========================================================
%     effort = mean(abs(action));
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     deadZone = movement < 1e-4;
% 
%     farFromTarget = meanAbsErr > 0.35;
% 
%     %% =========================================================
%     % Reward v2.6.1
%     %% =========================================================
% 
%     % 1) Progreso local: útil, pero no dominante
%     rProgress = ...
%         + 3.5 * max(dErr,0) * double(usefulMove) ...
%         - 2.5 * max(-dErr,0) * double(usefulMove);
% 
%     % 2) Distancia absoluta: penaliza estar lejos
%     % Usamos meanAbsErr para que esté alineada con MAD.
%     rDistance = -0.80 * meanAbsErr;
% 
%     % 3) Dirección
%     rAgreement = +0.45 * agreement;
%     rWrongDirection = -0.65 * wrongDirection;
% 
%     % 4) Bonus por estar cerca cada step
%     rNear    = +0.70 * nearBonus;
%     rSuccess = +1.20 * successBonus;
%     rTight   = +1.80 * tightBonus;
% 
%     % 5) Permanencia explícita
%     rStayNear    = +0.70 * double(stayedNear);
%     rStaySuccess = +1.00 * double(stayedSuccess);
% 
%     % 6) Penalización por abandonar zona buena
%     rLeaveNear    = -1.20 * double(leftNear);
%     rLeaveSuccess = -1.50 * double(leftSuccess);
% 
%     % 7) Penalizar no moverse si está lejos
%     rNoMoveFar = -0.35 * double(~usefulMove && farFromTarget);
% 
%     % 8) Penalizaciones suaves
%     rEffort = -0.08 * effort;
%     rOscillation = -0.20 * oscPenalty;
%     rDeadZone = -0.25 * double(deadZone && farFromTarget);
% 
%     %% =========================================================
%     % Reward total
%     %% =========================================================
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rStaySuccess + ...
%         rLeaveNear + ...
%         rLeaveSuccess + ...
%         rNoMoveFar + ...
%         rEffort + ...
%         rOscillation + ...
%         rDeadZone;
% 
%     %% =========================================================
%     % Clipping
%     %% =========================================================
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% =========================================================
%     % Reward individual por motor
%     %% =========================================================
%     rewardVector = ...
%         + 0.35 * double(agreementVec) ...
%         - 0.45 * double(wrongVec) ...
%         - 0.35 * absErr ...
%         - 0.02 * abs(action);
% 
%     %% =========================================================
%     % Info logs
%     %% =========================================================
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.prevMeanAbsErr = prevMeanAbsErr;
% 
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
% 
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
% 
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.tightBonus = tightBonus;
% 
%     info.stayedNear = stayedNear;
%     info.stayedSuccess = stayedSuccess;
%     info.leftNear = leftNear;
%     info.leftSuccess = leftSuccess;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rStaySuccess = rStaySuccess;
%     info.rLeaveNear = rLeaveNear;
%     info.rLeaveSuccess = rLeaveSuccess;
%     info.rNoMoveFar = rNoMoveFar;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end


% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % %%%%%%%%%%%%%%%%%%%%%%% reward cambios en hiperparametros para no saturar clipping v2.6.2 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.6.2: acercarse + quedarse cerca, con menor saturación.
% %
% % Cambio principal respecto a v2.6.1:
% %   - Se reducen rNear, rSuccess, rTight, rStayNear y rStaySuccess
% %     para disminuir clipping.
% %
% % Usa q_ref_pred porque step.m hace:
% %   this.flexConverted = q_ref_pred
% 
%     %% =========================================================
%     % Estado actual
%     %% =========================================================
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% =========================================================
%     % Error anterior
%     %% =========================================================
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% =========================================================
%     % Movimiento real
%     %% =========================================================
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     usefulMove = movement > 0.01;
% 
%     %% =========================================================
%     % Dirección deseada vs real
%     %% =========================================================
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% =========================================================
%     % Zonas de cercanía usando meanAbsErr
%     %% =========================================================
%     nearThrMean    = 0.30;
%     successThrMean = 0.20;
%     tightThrMean   = 0.12;
% 
%     nearBonus    = double(meanAbsErr < nearThrMean);
%     successBonus = double(meanAbsErr < successThrMean);
%     tightBonus   = double(meanAbsErr < tightThrMean);
% 
%     %% =========================================================
%     % Permanencia cerca usando meanAbsErr previo
%     %% =========================================================
%     if this.c <= 1 || isempty(this.meanDistLog) || isnan(this.meanDistLog(max(1,this.c-1)))
%         prevMeanAbsErr = meanAbsErr;
%     else
%         prevMeanAbsErr = this.meanDistLog(this.c-1);
%     end
% 
%     prevWasNear    = prevMeanAbsErr < nearThrMean;
%     prevWasSuccess = prevMeanAbsErr < successThrMean;
% 
%     isNear    = meanAbsErr < nearThrMean;
%     isSuccess = meanAbsErr < successThrMean;
% 
%     stayedNear    = prevWasNear && isNear;
%     stayedSuccess = prevWasSuccess && isSuccess;
% 
%     leftNear    = prevWasNear && ~isNear;
%     leftSuccess = prevWasSuccess && ~isSuccess;
% 
%     %% =========================================================
%     % Penalizaciones
%     %% =========================================================
%     effort = mean(abs(action));
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     deadZone = movement < 1e-4;
%     farFromTarget = meanAbsErr > 0.35;
% 
%     %% =========================================================
%     % Reward v2.6.2
%     %% =========================================================
% 
%     % 1) Progreso local
%     rProgress = ...
%         + 3.5 * max(dErr,0) * double(usefulMove) ...
%         - 2.5 * max(-dErr,0) * double(usefulMove);
% 
%     % 2) Distancia absoluta
%     rDistance = -0.80 * meanAbsErr;
% 
%     % 3) Dirección
%     rAgreement = +0.45 * agreement;
%     rWrongDirection = -0.65 * wrongDirection;
% 
%     % 4) Bonus por estar cerca, reducidos para evitar clipping
%     rNear    = +0.45 * nearBonus;
%     rSuccess = +0.75 * successBonus;
%     rTight   = +1.10 * tightBonus;
% 
%     % 5) Permanencia explícita, reducida
%     rStayNear    = +0.45 * double(stayedNear);
%     rStaySuccess = +0.65 * double(stayedSuccess);
% 
%     % 6) Penalización por abandonar zona buena
%     rLeaveNear    = -1.20 * double(leftNear);
%     rLeaveSuccess = -1.50 * double(leftSuccess);
% 
%     % 7) Penalizar no moverse si está lejos
%     rNoMoveFar = -0.35 * double(~usefulMove && farFromTarget);
% 
%     % 8) Penalizaciones suaves
%     rEffort = -0.08 * effort;
%     rOscillation = -0.20 * oscPenalty;
%     rDeadZone = -0.25 * double(deadZone && farFromTarget);
% 
%     %% =========================================================
%     % Reward total
%     %% =========================================================
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rStaySuccess + ...
%         rLeaveNear + ...
%         rLeaveSuccess + ...
%         rNoMoveFar + ...
%         rEffort + ...
%         rOscillation + ...
%         rDeadZone;
% 
%     %% =========================================================
%     % Clipping
%     %% =========================================================
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     %% =========================================================
%     % Reward individual por motor
%     %% =========================================================
%     rewardVector = ...
%         + 0.35 * double(agreementVec) ...
%         - 0.45 * double(wrongVec) ...
%         - 0.35 * absErr ...
%         - 0.02 * abs(action);
% 
%     %% =========================================================
%     % Info logs
%     %% =========================================================
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.prevMeanAbsErr = prevMeanAbsErr;
% 
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
% 
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
% 
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.tightBonus = tightBonus;
% 
%     info.stayedNear = stayedNear;
%     info.stayedSuccess = stayedSuccess;
%     info.leftNear = leftNear;
%     info.leftSuccess = leftSuccess;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rStaySuccess = rStaySuccess;
%     info.rLeaveNear = rLeaveNear;
%     info.rLeaveSuccess = rLeaveSuccess;
%     info.rNoMoveFar = rNoMoveFar;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end



% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % %%%%%%%%%%%%%%%%%%%%%%% reward stay 2.6.2 lower bonus %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.6.3: acercarse + quedarse cerca, con bonus más moderados.
% %
% % Objetivo:
% %   - Mantener la tendencia positiva observada en 3000 episodios.
% %   - Reducir clipping.
% %   - Reducir colapso hacia dead-zone / pocas acciones.
% %
% % Usa q_ref_pred porque step.m hace:
% %   this.flexConverted = q_ref_pred
% 
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% Error anterior
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% Movimiento real
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     usefulMove = movement > 0.01;
% 
%     %% Dirección
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% Cercanía usando meanAbsErr
%     nearThrMean    = 0.30;
%     successThrMean = 0.20;
%     tightThrMean   = 0.12;
% 
%     nearBonus    = double(meanAbsErr < nearThrMean);
%     successBonus = double(meanAbsErr < successThrMean);
%     tightBonus   = double(meanAbsErr < tightThrMean);
% 
%     %% Permanencia
%     if this.c <= 1 || isempty(this.meanDistLog) || isnan(this.meanDistLog(max(1,this.c-1)))
%         prevMeanAbsErr = meanAbsErr;
%     else
%         prevMeanAbsErr = this.meanDistLog(this.c-1);
%     end
% 
%     prevWasNear    = prevMeanAbsErr < nearThrMean;
%     prevWasSuccess = prevMeanAbsErr < successThrMean;
% 
%     isNear    = meanAbsErr < nearThrMean;
%     isSuccess = meanAbsErr < successThrMean;
% 
%     stayedNear    = prevWasNear && isNear;
%     stayedSuccess = prevWasSuccess && isSuccess;
% 
%     leftNear    = prevWasNear && ~isNear;
%     leftSuccess = prevWasSuccess && ~isSuccess;
% 
%     %% Penalizaciones
%     effort = mean(abs(action));
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     deadZone = movement < 1e-4;
%     farFromTarget = meanAbsErr > 0.35;
% 
%     %% Reward v2.6.3
% 
%     rProgress = ...
%         + 3.5 * max(dErr,0) * double(usefulMove) ...
%         - 2.5 * max(-dErr,0) * double(usefulMove);
% 
%     rDistance = -0.80 * meanAbsErr;
% 
%     rAgreement = +0.45 * agreement;
%     rWrongDirection = -0.65 * wrongDirection;
% 
%     % Bonus reducidos respecto a v2.6.2
%     rNear    = +0.30 * nearBonus;
%     rSuccess = +0.50 * successBonus;
%     rTight   = +0.80 * tightBonus;
% 
%     % Permanencia reducida
%     rStayNear    = +0.30 * double(stayedNear);
%     rStaySuccess = +0.45 * double(stayedSuccess);
% 
%     % Penalización por abandonar zona buena se mantiene
%     rLeaveNear    = -1.20 * double(leftNear);
%     rLeaveSuccess = -1.50 * double(leftSuccess);
% 
%     rNoMoveFar = -0.35 * double(~usefulMove && farFromTarget);
% 
%     rEffort = -0.08 * effort;
%     rOscillation = -0.20 * oscPenalty;
% 
%     % Aumentamos levemente castigo a dead-zone si está lejos,
%     % para evitar quedarse quieto demasiado pronto.
%     rDeadZone = -0.35 * double(deadZone && farFromTarget);
% 
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rStaySuccess + ...
%         rLeaveNear + ...
%         rLeaveSuccess + ...
%         rNoMoveFar + ...
%         rEffort + ...
%         rOscillation + ...
%         rDeadZone;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     rewardVector = ...
%         + 0.35 * double(agreementVec) ...
%         - 0.45 * double(wrongVec) ...
%         - 0.35 * absErr ...
%         - 0.02 * abs(action);
% 
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.prevMeanAbsErr = prevMeanAbsErr;
% 
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
% 
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
% 
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.tightBonus = tightBonus;
% 
%     info.stayedNear = stayedNear;
%     info.stayedSuccess = stayedSuccess;
%     info.leftNear = leftNear;
%     info.leftSuccess = leftSuccess;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rStaySuccess = rStaySuccess;
%     info.rLeaveNear = rLeaveNear;
%     info.rLeaveSuccess = rLeaveSuccess;
%     info.rNoMoveFar = rNoMoveFar;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end


% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%% REWARD 2.6.4 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%% STATE 60 CON a_PreQ%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.6.4-State60
% %
% % Objetivo:
% %   - Mantener la estructura exitosa de v2.6.3.
% %   - Reducir la tendencia conservadora observada en State60.
% %   - Penalizar dead-zone antes de alcanzar éxito.
% %   - Premiar movimiento útil que realmente reduce el error.
% %   - Penalizar suavemente acción cero cuando aún no se alcanzó éxito.
% %
% % Recomendada para:
% %   State60 = 40 EMG + 4 q + 4 q_ref_pred + 4 err + 4 dq + 4 a_prev
% 
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% Error anterior
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% Movimiento real
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     usefulMove = movement > 0.01;
% 
%     %% Dirección
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% Cercanía
%     nearThrMean    = 0.30;
%     successThrMean = 0.20;
%     tightThrMean   = 0.12;
% 
%     nearBonus    = double(meanAbsErr < nearThrMean);
%     successBonus = double(meanAbsErr < successThrMean);
%     tightBonus   = double(meanAbsErr < tightThrMean);
% 
%     %% Permanencia
%     if this.c <= 1 || isempty(this.meanDistLog) || isnan(this.meanDistLog(max(1,this.c-1)))
%         prevMeanAbsErr = meanAbsErr;
%     else
%         prevMeanAbsErr = this.meanDistLog(this.c-1);
%     end
% 
%     prevWasNear    = prevMeanAbsErr < nearThrMean;
%     prevWasSuccess = prevMeanAbsErr < successThrMean;
% 
%     isNear    = meanAbsErr < nearThrMean;
%     isSuccess = meanAbsErr < successThrMean;
% 
%     stayedNear    = prevWasNear && isNear;
%     stayedSuccess = prevWasSuccess && isSuccess;
% 
%     leftNear    = prevWasNear && ~isNear;
%     leftSuccess = prevWasSuccess && ~isSuccess;
% 
%     %% Penalizaciones auxiliares
%     effort = mean(abs(action));
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     deadZone = movement < 1e-4;
% 
%     notSuccessful = meanAbsErr > successThrMean;
%     farFromTarget = meanAbsErr > 0.35;
% 
%     zeroAction = all(action == 0);
% 
%     %% Reward v2.6.4-State60
% 
%     rProgress = ...
%         + 3.5 * max(dErr,0) * double(usefulMove) ...
%         - 2.5 * max(-dErr,0) * double(usefulMove);
% 
%     rDistance = -0.80 * meanAbsErr;
% 
%     rAgreement = +0.45 * agreement;
%     rWrongDirection = -0.65 * wrongDirection;
% 
%     rNear    = +0.30 * nearBonus;
%     rSuccess = +0.50 * successBonus;
%     rTight   = +0.80 * tightBonus;
% 
%     rStayNear    = +0.30 * double(stayedNear);
%     rStaySuccess = +0.45 * double(stayedSuccess);
% 
%     rLeaveNear    = -1.20 * double(leftNear);
%     rLeaveSuccess = -1.50 * double(leftSuccess);
% 
%     rNoMoveFar = -0.35 * double(~usefulMove && farFromTarget);
% 
%     rEffort = -0.08 * effort;
%     rOscillation = -0.20 * oscPenalty;
% 
%     % Cambio 1: penaliza dead-zone mientras no se haya alcanzado éxito.
%     rDeadZone = -0.45 * double(deadZone && notSuccessful);
% 
%     % Cambio 2: premia movimiento útil que reduce error.
%     rUsefulImprovement = +0.25 * double(usefulMove && improved);
% 
%     % Cambio 3: penaliza acción cero si todavía no está en zona de éxito.
%     rZeroActionNotSuccess = -0.25 * double(zeroAction && notSuccessful);
% 
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rStaySuccess + ...
%         rLeaveNear + ...
%         rLeaveSuccess + ...
%         rNoMoveFar + ...
%         rEffort + ...
%         rOscillation + ...
%         rDeadZone + ...
%         rUsefulImprovement + ...
%         rZeroActionNotSuccess;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     rewardVector = ...
%         + 0.35 * double(agreementVec) ...
%         - 0.45 * double(wrongVec) ...
%         - 0.35 * absErr ...
%         - 0.02 * abs(action);
% 
%     %% Info
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.prevMeanAbsErr = prevMeanAbsErr;
% 
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
% 
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
% 
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.tightBonus = tightBonus;
% 
%     info.stayedNear = stayedNear;
%     info.stayedSuccess = stayedSuccess;
%     info.leftNear = leftNear;
%     info.leftSuccess = leftSuccess;
% 
%     info.zeroAction = zeroAction;
%     info.notSuccessful = notSuccessful;
%     info.farFromTarget = farFromTarget;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rStaySuccess = rStaySuccess;
%     info.rLeaveNear = rLeaveNear;
%     info.rLeaveSuccess = rLeaveSuccess;
%     info.rNoMoveFar = rNoMoveFar;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rUsefulImprovement = rUsefulImprovement;
%     info.rZeroActionNotSuccess = rZeroActionNotSuccess;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%% REWARD 2.6.6 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%% Modificacion a 2.6.5, estado 60 con a_PrefQ %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward v2.6.6-State60-aPrevQ-AntiFreeze
% %
% % Objetivo:
% %   - Mantener la estabilidad observada con State60 + a_prevQ.
% %   - Reducir dead-zone e inmovilidad excesiva.
% %   - Castigar más fuerte no moverse cuando está lejos.
% %   - Mantener recompensa por progreso y cercanía.
% %   - Evitar volver al comportamiento de movimiento caótico de v2.6.4.
% %
% % Recomendada para:
% %   State60 = 40 EMG + 4 q + 4 q_ref_pred + 4 err + 4 dq + 4 a_prevQ
% 
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% Error anterior
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% Movimiento real
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     usefulMove = movement > 0.01;
% 
%     %% Dirección
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% Cercanía
%     nearThrMean    = 0.30;
%     successThrMean = 0.20;
%     tightThrMean   = 0.12;
% 
%     nearBonus    = double(meanAbsErr < nearThrMean);
%     successBonus = double(meanAbsErr < successThrMean);
%     tightBonus   = double(meanAbsErr < tightThrMean);
% 
%     %% Permanencia
%     if this.c <= 1 || isempty(this.meanDistLog) || isnan(this.meanDistLog(max(1,this.c-1)))
%         prevMeanAbsErr = meanAbsErr;
%     else
%         prevMeanAbsErr = this.meanDistLog(this.c-1);
%     end
% 
%     prevWasNear    = prevMeanAbsErr < nearThrMean;
%     prevWasSuccess = prevMeanAbsErr < successThrMean;
% 
%     isNear    = meanAbsErr < nearThrMean;
%     isSuccess = meanAbsErr < successThrMean;
% 
%     stayedNear    = prevWasNear && isNear;
%     stayedSuccess = prevWasSuccess && isSuccess;
% 
%     leftNear    = prevWasNear && ~isNear;
%     leftSuccess = prevWasSuccess && ~isSuccess;
% 
%     %% Penalizaciones auxiliares
%     effort = mean(abs(action));
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     deadZone = movement < 1e-4;
% 
%     notSuccessful = meanAbsErr > successThrMean;
%     farFromTarget = meanAbsErr > 0.35;
% 
%     zeroAction = all(action == 0);
% 
%     %% Reward v2.6.6-State60-aPrevQ-AntiFreeze
% 
%     rProgress = ...
%         + 3.5 * max(dErr,0) * double(usefulMove) ...
%         - 2.5 * max(-dErr,0) * double(usefulMove);
% 
%     rDistance = -1.20 * meanAbsErr;
% 
%     rAgreement = +0.45 * agreement;
%     rWrongDirection = -0.65 * wrongDirection;
% 
%     rNear    = +0.30 * nearBonus;
%     rSuccess = +0.50 * successBonus;
%     rTight   = +0.80 * tightBonus;
% 
%     rStayNear    = +0.30 * double(stayedNear);
%     rStaySuccess = +0.45 * double(stayedSuccess);
% 
%     rLeaveNear    = -1.20 * double(leftNear);
%     rLeaveSuccess = -1.50 * double(leftSuccess);
% 
%     % Aumentado respecto a v2.6.5
%     rNoMoveFar = -0.75 * double(~usefulMove && farFromTarget);
% 
%     rEffort = -0.08 * effort;
%     rOscillation = -0.20 * oscPenalty;
% 
%     % Aumentado respecto a v2.6.5
%     rDeadZone = -0.60 * double(deadZone && farFromTarget);
% 
%     % Se mantiene moderado para no volver a movimiento caótico
%     rUsefulImprovement = +0.12 * double(usefulMove && improved);
% 
%     % Castigo suave si el agente elige acción cero antes del éxito
%     rZeroActionNotSuccess = -0.08 * double(zeroAction && notSuccessful);
% 
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rStaySuccess + ...
%         rLeaveNear + ...
%         rLeaveSuccess + ...
%         rNoMoveFar + ...
%         rEffort + ...
%         rOscillation + ...
%         rDeadZone + ...
%         rUsefulImprovement + ...
%         rZeroActionNotSuccess;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     rewardVector = ...
%         + 0.35 * double(agreementVec) ...
%         - 0.45 * double(wrongVec) ...
%         - 0.35 * absErr ...
%         - 0.02 * abs(action);
% 
%     %% Info
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.prevMeanAbsErr = prevMeanAbsErr;
% 
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
% 
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
%     info.deadZone = deadZone;
% 
%     info.nearBonus = nearBonus;
%     info.successBonus = successBonus;
%     info.tightBonus = tightBonus;
% 
%     info.stayedNear = stayedNear;
%     info.stayedSuccess = stayedSuccess;
%     info.leftNear = leftNear;
%     info.leftSuccess = leftSuccess;
% 
%     info.zeroAction = zeroAction;
%     info.notSuccessful = notSuccessful;
%     info.farFromTarget = farFromTarget;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rStaySuccess = rStaySuccess;
%     info.rLeaveNear = rLeaveNear;
%     info.rLeaveSuccess = rLeaveSuccess;
%     info.rNoMoveFar = rNoMoveFar;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rDeadZone = rDeadZone;
%     info.rUsefulImprovement = rUsefulImprovement;
%     info.rZeroActionNotSuccess = rZeroActionNotSuccess;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end



% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%% reward stay 2.6.2 lower bonus %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % %%%%%%%%%%%%%%%%%%%%%%%% state 56 la mejor reward %%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% Reward !!!! v2.6.3 !!!!: acercarse + quedarse cerca, con bonus más moderados.
%
% Objetivo:
%   - Mantener la tendencia positiva observada en 3000 episodios.
%   - Reducir clipping.
%   - Reducir colapso hacia dead-zone / pocas acciones.
%
% Usa q_ref_pred porque step.m hace:
%   this.flexConverted = q_ref_pred

    q     = this.adjustEnc(end,:);
    q_ref = this.flexConverted(end,:);

    e = q - q_ref;
    absErr = abs(e);

    currErrNorm = norm(e);
    meanAbsErr  = mean(absErr);

    %% Error anterior
    if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
        prevErrNorm = currErrNorm;
    else
        prevErrNorm = this.errNormLog(this.c-1);
    end

    dErr = prevErrNorm - currErrNorm;
    improved = dErr > 0;

    %% Movimiento real
    if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
        dq = zeros(1,4);
    else
        prevQ = this.qLog(this.c-1,:);
        dq = q - prevQ;
    end

    movement = norm(dq);
    usefulMove = movement > 0.01;

    %% Dirección
    desiredDir = sign(q_ref - q);
    actualDir  = sign(dq);

    agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
    wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);

    agreement = mean(double(agreementVec));
    wrongDirection = mean(double(wrongVec));

    %% Cercanía usando meanAbsErr
    nearThrMean    = 0.30;
    successThrMean = 0.20;
    tightThrMean   = 0.12;

    nearBonus    = double(meanAbsErr < nearThrMean);
    successBonus = double(meanAbsErr < successThrMean);
    tightBonus   = double(meanAbsErr < tightThrMean);

    %% Permanencia
    if this.c <= 1 || isempty(this.meanDistLog) || isnan(this.meanDistLog(max(1,this.c-1)))
        prevMeanAbsErr = meanAbsErr;
    else
        prevMeanAbsErr = this.meanDistLog(this.c-1);
    end

    prevWasNear    = prevMeanAbsErr < nearThrMean;
    prevWasSuccess = prevMeanAbsErr < successThrMean;

    isNear    = meanAbsErr < nearThrMean;
    isSuccess = meanAbsErr < successThrMean;

    stayedNear    = prevWasNear && isNear;
    stayedSuccess = prevWasSuccess && isSuccess;

    leftNear    = prevWasNear && ~isNear;
    leftSuccess = prevWasSuccess && ~isSuccess;

    %% Penalizaciones
    effort = mean(abs(action));

    if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
        oscPenalty = 0;
    else
        prevDQ = this.dqLog(this.c-1,:);
        oscPenalty = mean(abs(dq - prevDQ));
    end

    deadZone = movement < 1e-4;
    farFromTarget = meanAbsErr > 0.35;

    %% Reward v2.6.3

    rProgress = ...
        + 3.5 * max(dErr,0) * double(usefulMove) ...
        - 2.5 * max(-dErr,0) * double(usefulMove);

    rDistance = -0.80 * meanAbsErr;

    rAgreement = +0.45 * agreement;
    rWrongDirection = -0.65 * wrongDirection;

    % Bonus reducidos respecto a v2.6.2
    rNear    = +0.30 * nearBonus;
    rSuccess = +0.50 * successBonus;
    rTight   = +0.80 * tightBonus;

    % Permanencia reducida
    rStayNear    = +0.30 * double(stayedNear);
    rStaySuccess = +0.45 * double(stayedSuccess);

    % Penalización por abandonar zona buena se mantiene
    rLeaveNear    = -1.20 * double(leftNear);
    rLeaveSuccess = -1.50 * double(leftSuccess);

    rNoMoveFar = -0.35 * double(~usefulMove && farFromTarget);

    rEffort = -0.08 * effort;
    rOscillation = -0.20 * oscPenalty;

    % Aumentamos levemente castigo a dead-zone si está lejos,
    % para evitar quedarse quieto demasiado pronto.
    rDeadZone = -0.35 * double(deadZone && farFromTarget);

    rewardRaw = ...
        rProgress + ...
        rDistance + ...
        rAgreement + ...
        rWrongDirection + ...
        rNear + ...
        rSuccess + ...
        rTight + ...
        rStayNear + ...
        rStaySuccess + ...
        rLeaveNear + ...
        rLeaveSuccess + ...
        rNoMoveFar + ...
        rEffort + ...
        rOscillation + ...
        rDeadZone;

    reward = max(min(rewardRaw, 2.5), -2.5);
    isClipped = abs(rewardRaw) > 2.5;

    rewardVector = ...
        + 0.35 * double(agreementVec) ...
        - 0.45 * double(wrongVec) ...
        - 0.35 * absErr ...
        - 0.02 * abs(action);

    info.dErr = dErr;
    info.currErrNorm = currErrNorm;
    info.meanAbsErr = meanAbsErr;
    info.prevMeanAbsErr = prevMeanAbsErr;

    info.movement = movement;
    info.usefulMove = usefulMove;
    info.improved = improved;

    info.agreement = agreement;
    info.wrongDirection = wrongDirection;
    info.deadZone = deadZone;

    info.nearBonus = nearBonus;
    info.successBonus = successBonus;
    info.tightBonus = tightBonus;

    info.stayedNear = stayedNear;
    info.stayedSuccess = stayedSuccess;
    info.leftNear = leftNear;
    info.leftSuccess = leftSuccess;

    info.rProgress = rProgress;
    info.rDistance = rDistance;
    info.rAgreement = rAgreement;
    info.rWrongDirection = rWrongDirection;
    info.rNear = rNear;
    info.rSuccess = rSuccess;
    info.rTight = rTight;
    info.rStayNear = rStayNear;
    info.rStaySuccess = rStaySuccess;
    info.rLeaveNear = rLeaveNear;
    info.rLeaveSuccess = rLeaveSuccess;
    info.rNoMoveFar = rNoMoveFar;
    info.rEffort = rEffort;
    info.rOscillation = rOscillation;
    info.rDeadZone = rDeadZone;

    info.rewardRaw = rewardRaw;
    info.rewardClipped = reward;
    info.isClipped = isClipped;
end





% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%% REWARD 2.6.7 - State 52 con a_Pref(4) %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %function [reward, rewardVector, info] = legacy_distanceRewarding(this, action)
% % Reward !!!!!!v2.7.0-State52-NoQrefInState!!!!!!!!
% %
% % Diseñada para:
% %   State52 = 40 EMG + 4 q + 4 dq + 4 a_prev
% %
% % IMPORTANTE:
% %   q_ref_pred NO entra al estado.
% %   q_ref_pred solo se usa internamente para calcular la recompensa.
% %
% % Objetivo:
% %   Evitar que el agente gane recompensa quedándose quieto.
% 
%     disp("USING REWARD v2.7.0 STATE52 NO-QREF-IN-STATE");
% 
%     %% Estado actual y referencia interna
%     q     = this.adjustEnc(end,:);
%     q_ref = this.flexConverted(end,:);
% 
%     e = q - q_ref;
%     absErr = abs(e);
% 
%     currErrNorm = norm(e);
%     meanAbsErr  = mean(absErr);
% 
%     %% Error anterior
%     if this.c <= 1 || isempty(this.errNormLog) || isnan(this.errNormLog(max(1,this.c-1)))
%         prevErrNorm = currErrNorm;
%     else
%         prevErrNorm = this.errNormLog(this.c-1);
%     end
% 
%     dErr = prevErrNorm - currErrNorm;
%     improved = dErr > 0;
% 
%     %% Movimiento real
%     if this.c <= 1 || isempty(this.qLog) || any(isnan(this.qLog(max(1,this.c-1),:)))
%         dq = zeros(1,4);
%     else
%         prevQ = this.qLog(this.c-1,:);
%         dq = q - prevQ;
%     end
% 
%     movement = norm(dq);
%     usefulMove = movement > 0.01;
% 
%     %% Dirección
%     desiredDir = sign(q_ref - q);
%     actualDir  = sign(dq);
% 
%     agreementVec = (desiredDir == actualDir) & (actualDir ~= 0);
%     wrongVec     = (desiredDir ~= actualDir) & (actualDir ~= 0);
% 
%     agreement = mean(double(agreementVec));
%     wrongDirection = mean(double(wrongVec));
% 
%     %% Umbrales
%     nearThrMean    = 0.30;
%     successThrMean = 0.20;
%     tightThrMean   = 0.12;
% 
%     isNear    = meanAbsErr < nearThrMean;
%     isSuccess = meanAbsErr < successThrMean;
%     isTight   = meanAbsErr < tightThrMean;
% 
%     %% Cercanía activa
%     activeNear    = isNear    && usefulMove && improved;
%     activeSuccess = isSuccess && usefulMove && improved;
%     activeTight   = isTight   && usefulMove && improved;
% 
%     %% Permanencia
%     if this.c <= 1 || isempty(this.meanDistLog) || isnan(this.meanDistLog(max(1,this.c-1)))
%         prevMeanAbsErr = meanAbsErr;
%     else
%         prevMeanAbsErr = this.meanDistLog(this.c-1);
%     end
% 
%     prevWasNear    = prevMeanAbsErr < nearThrMean;
%     prevWasSuccess = prevMeanAbsErr < successThrMean;
% 
%     stayedNear    = prevWasNear && isNear;
%     stayedSuccess = prevWasSuccess && isSuccess;
% 
%     leftNear    = prevWasNear && ~isNear;
%     leftSuccess = prevWasSuccess && ~isSuccess;
% 
%     %% Penalizaciones auxiliares
%     effort = mean(abs(action));
% 
%     if this.c <= 2 || isempty(this.dqLog) || any(isnan(this.dqLog(max(1,this.c-1),:)))
%         oscPenalty = 0;
%     else
%         prevDQ = this.dqLog(this.c-1,:);
%         oscPenalty = mean(abs(dq - prevDQ));
%     end
% 
%     zeroAction = all(action == 0);
%     deadZone = movement < 1e-4;
% 
%     notSuccessful = meanAbsErr > successThrMean;
%     farFromTarget = meanAbsErr > 0.35;
% 
%     %% Reward v2.7.0
% 
%     rProgress = ...
%         + 4.0 * max(dErr,0) * double(usefulMove) ...
%         - 3.0 * max(-dErr,0) * double(usefulMove);
% 
%     rDistance = -1.00 * meanAbsErr;
% 
%     rAgreement = +0.45 * agreement;
%     rWrongDirection = -0.75 * wrongDirection;
% 
%     % Bonus SOLO si hubo movimiento útil Y mejora real
%     rNear    = +0.25 * double(activeNear);
%     rSuccess = +0.45 * double(activeSuccess);
%     rTight   = +0.70 * double(activeTight);
% 
%     % Permanencia solo si no está en dead-zone
%     rStayNear    = +0.10 * double(stayedNear    && ~deadZone);
%     rStaySuccess = +0.20 * double(stayedSuccess && ~deadZone);
% 
%     rLeaveNear    = -1.20 * double(leftNear);
%     rLeaveSuccess = -1.50 * double(leftSuccess);
% 
%     % Castigos anti-freeze
%     rNoMoveNotSuccess = -0.80 * double(deadZone && notSuccessful);
%     rZeroAction       = -0.50 * double(zeroAction && notSuccessful);
% 
%     % Si está cerca pero quieto, no gana gratis
%     rPassiveNear = -0.50 * double(isNear && deadZone && ~improved);
% 
%     rEffort = -0.06 * effort;
%     rOscillation = -0.20 * oscPenalty;
% 
%     rUsefulImprovement = +0.20 * double(usefulMove && improved);
% 
%     rewardRaw = ...
%         rProgress + ...
%         rDistance + ...
%         rAgreement + ...
%         rWrongDirection + ...
%         rNear + ...
%         rSuccess + ...
%         rTight + ...
%         rStayNear + ...
%         rStaySuccess + ...
%         rLeaveNear + ...
%         rLeaveSuccess + ...
%         rNoMoveNotSuccess + ...
%         rZeroAction + ...
%         rPassiveNear + ...
%         rEffort + ...
%         rOscillation + ...
%         rUsefulImprovement;
% 
%     reward = max(min(rewardRaw, 2.5), -2.5);
%     isClipped = abs(rewardRaw) > 2.5;
% 
%     rewardVector = ...
%         + 0.35 * double(agreementVec) ...
%         - 0.45 * double(wrongVec) ...
%         - 0.35 * absErr ...
%         - 0.02 * abs(action);
% 
%     %% Info
%     info.dErr = dErr;
%     info.currErrNorm = currErrNorm;
%     info.meanAbsErr = meanAbsErr;
%     info.prevMeanAbsErr = prevMeanAbsErr;
% 
%     info.movement = movement;
%     info.usefulMove = usefulMove;
%     info.improved = improved;
% 
%     info.agreement = agreement;
%     info.wrongDirection = wrongDirection;
% 
%     info.isNear = isNear;
%     info.isSuccess = isSuccess;
%     info.isTight = isTight;
% 
%     info.activeNear = activeNear;
%     info.activeSuccess = activeSuccess;
%     info.activeTight = activeTight;
% 
%     info.stayedNear = stayedNear;
%     info.stayedSuccess = stayedSuccess;
%     info.leftNear = leftNear;
%     info.leftSuccess = leftSuccess;
% 
%     info.zeroAction = zeroAction;
%     info.deadZone = deadZone;
%     info.notSuccessful = notSuccessful;
%     info.farFromTarget = farFromTarget;
% 
%     info.rProgress = rProgress;
%     info.rDistance = rDistance;
%     info.rAgreement = rAgreement;
%     info.rWrongDirection = rWrongDirection;
%     info.rNear = rNear;
%     info.rSuccess = rSuccess;
%     info.rTight = rTight;
%     info.rStayNear = rStayNear;
%     info.rStaySuccess = rStaySuccess;
%     info.rLeaveNear = rLeaveNear;
%     info.rLeaveSuccess = rLeaveSuccess;
%     info.rNoMoveNotSuccess = rNoMoveNotSuccess;
%     info.rZeroAction = rZeroAction;
%     info.rPassiveNear = rPassiveNear;
%     info.rEffort = rEffort;
%     info.rOscillation = rOscillation;
%     info.rUsefulImprovement = rUsefulImprovement;
% 
%     % Compatibilidad con logs existentes
%     info.nearBonus = double(activeNear);
%     info.successBonus = double(activeSuccess);
%     info.tightBonus = double(activeTight);
% 
%     info.rDeadZone = rNoMoveNotSuccess + rZeroAction + rPassiveNear;
% 
%     info.rewardRaw = rewardRaw;
%     info.rewardClipped = reward;
%     info.isClipped = isClipped;
% end