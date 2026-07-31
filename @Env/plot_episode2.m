
function plot_episode2(this)

if this.episodeCounter > 1 && this.c > 1

    %% Carpeta de guardado
    if ~isempty(this.episode_folder)
        saveDir = fullfile(this.episode_folder, "eval_episode_plots");
    else
        saveDir = fullfile(pwd, "eval_episode_plots");
    end

    if ~exist(saveDir, "dir")
        mkdir(saveDir);
    end

    %% Obtener datos
    aux_1 = this.encoderAdjustedLog(1:this.c);
    aux_2 = this.flexConvertedLog(1:this.c);

    aux_1 = aux_1(~cellfun(@isempty, aux_1));
    aux_2 = aux_2(~cellfun(@isempty, aux_2));

    if isempty(aux_1) || isempty(aux_2)
        warning("plot_episode2: datos vacíos.");
        return;
    end

    prosthesis_position = cat(1, aux_1{:});
    glove_position      = cat(1, aux_2{:});

    %% Interpolar glove al largo de motores
    N = size(prosthesis_position, 1);
    M = size(glove_position, 1);

    xMotor = 1:N;
    xGlove = linspace(1, N, M);

    glove_interp = zeros(N, 4);

    for k = 1:4
        glove_interp(:,k) = interp1(xGlove, glove_position(:,k), ...
            xMotor, "linear", "extrap");
    end

    %% Plot
    f = figure("Visible","off");
    set(f, "Units", "normalized", "OuterPosition", [0 0 1 1]);

    for i = 1:4
        ax = subplot(4, 1, i, "Parent", f);
        cla(ax);
        hold(ax, "on");
        grid(ax, "on");

        plot(ax, xMotor, prosthesis_position(:, i), "LineWidth", 1.2);
        plot(ax, xMotor, glove_interp(:, i), "LineWidth", 1.2);

        legend(ax, sprintf("Prosthesis motor %d", i), ...
            "Flexion glove", "Location", "southwest");

        xlim(ax, [1 N]);

        if i == 1
            title(ax, sprintf("Episode %d", this.episodeCounter - 1));
        elseif i == 4
            xlabel(ax, "Step in episode");
        end
    end

    drawnow;

    %% Guardar
    ep = this.episodeCounter - 1;

    exportgraphics(f, ...
        fullfile(saveDir, sprintf("Eval_Ep_%04d_plot_episode2.png", ep)), ...
        "Resolution", 200);

    savefig(f, ...
        fullfile(saveDir, sprintf("Eval_Ep_%04d_plot_episode2.fig", ep)));

    close(f);
end

end







% function plot_episode2(this)
% %plot_episode() plots at the end of the episode.
% %
% 
% %{
% Laboratorio de Inteligencia y Visión Artificial
% ESCUELA POLITÉCNICA NACIONAL
% Quito - Ecuador
% 
% autor: Laboratorio IA
% jonathan.a.zea@ieee.org
% 
% "I find that I don't understand things unless I try to program them."
% -Donald E. Knuth
% 
% 26 February 2024
% %}
% 
% %% Plotting
% % to faster training not plot or plot not all episode, skipping any other
% if this.episodeCounter > 1
%     f = figure(1);
% 
%     % just getting vars...
%     aux_1 = this.encoderAdjustedLog(1:this.c);
%     aux_2 = this.flexConvertedLog(1:this.c);
% 
%     prosthesis_position = cat(1, aux_1{:});
%     glove_position = cat(1, aux_2{:});
%     for i = 1:4
%         ax = subplot(4, 1, i, "Parent", f);
%         cla(ax);
%         hold(ax, "on");
% 
%         plot(ax, prosthesis_position(:, i));
%         plot(ax, glove_position(:, i));
%         legend(ax, sprintf("Prosthesis motor %d", i), "Flexion glove", ...
%             "Location","southwest")
% 
%         if i == 1
%             title(ax, sprintf("Episode %d", this.episodeCounter - 1))
%         elseif i ==4
%             xlabel(ax, "Step in episode")
%         end
%     end
%     drawnow
% end