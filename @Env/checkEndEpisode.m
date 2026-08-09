function isDone = checkEndEpisode(this)
% checkEndEpisode
%
% Determina si el episodio debe terminar y registra su causa.
%
% Datos pregrabados:
%   - EMG
%   - Glove
%   - Both
%   - MaxSteps
%
% Ejecucion no pregrabada:
%   - EpisodeDuration
%   - MaxSteps

    %% Estado de las posibles condiciones de terminacion
    maxStepsDone = ...
        this.c >= this.maxNumberStepsInEpisodes;

    if this.usePrerecorded

        myoDone = logical(this.myo.exhausted);
        gloveDone = logical(this.glove.exhausted);

        isDone = ...
            myoDone || ...
            gloveDone || ...
            maxStepsDone;

        if isDone

            % Priorizar el agotamiento real de los datos sobre MaxSteps.
            if myoDone && gloveDone

                this.terminationReason = "Both";

            elseif myoDone

                this.terminationReason = "EMG";

            elseif gloveDone

                this.terminationReason = "Glove";

            elseif maxStepsDone

                this.terminationReason = "MaxSteps";

            else

                this.terminationReason = "Unknown";
            end

        else
            this.terminationReason = "";
        end

    else

        % Ejecucion con dispositivos o tiempo real.
        durationDone = ...
            this.episodeTic.elapsed_time >= ...
            this.episodeDuration;

        isDone = ...
            durationDone || ...
            maxStepsDone;

        if isDone

            if durationDone

                this.terminationReason = ...
                    "EpisodeDuration";

            elseif maxStepsDone

                this.terminationReason = ...
                    "MaxSteps";

            else

                this.terminationReason = ...
                    "Unknown";
            end

        else
            this.terminationReason = "";
        end
    end

    % Mantener sincronizada la propiedad interna del entorno.
    this.isDone = isDone;
end




% function isDone = checkEndEpisode(this)
% %this.checkEndEpisode returns the flag isDone when the episode has
% %finished. When using prerecorded, waits till data is exhausted, ignores episode duration.
% 
% 
% % # ---- motors are still in the home position after a period of time
% 
% % # ---- the hand reached the desired position
% 
% % # ---- the episode was too long
% % when prerecorded
% if this.usePrerecorded
%     % ignores episode duration when using prerecorded
%     isDone = this.myo.exhausted || this.glove.exhausted;
% else
%     isDone = this.episodeTic.elapsed_time >= this.episodeDuration;
% end
% this.isDone = isDone;
% end
