function plot_episode(this)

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
        warning("plot_episode: datos vacíos.");
        return;
    end

    prosthesis_position = cat(1, aux_1{:});
    glove_position      = cat(1, aux_2{:});

    aux_actions  = this.actionLog(1:this.c, :);
    aux_actions2 = this.actionSatLog(1:this.c, :);
    aux_rewards_individual = this.rewardIndividualLog(1:this.c, :);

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

    action_indices = round(linspace(1, N, size(aux_actions, 1)));

    %% Plot
    f = figure("Visible","off");
    set(f, "Units", "normalized", "OuterPosition", [0 0 1 1]);

    for i = 1:4

        %% Acción raw
        ax1 = subplot(4, 2, 2*i-1, "Parent", f);
        cla(ax1);
        hold(ax1, "on");
        grid(ax1, "on");

        plot(ax1, xMotor, prosthesis_position(:, i), "LineWidth", 1.2);
        plot(ax1, xMotor, glove_interp(:, i), "LineWidth", 1.2);

        for j = 1:length(action_indices)
            idx = action_indices(j);
            idx = max(1, min(N, idx));

            action_value = aux_actions(j, i);

            if ~isnan(action_value)
                plot(ax1, idx, prosthesis_position(idx, i), "r.", ...
                    "MarkerSize", 10);

                text(ax1, idx, prosthesis_position(idx, i), ...
                    sprintf("%d", action_value), ...
                    "VerticalAlignment", "bottom", ...
                    "HorizontalAlignment", "right", ...
                    "FontSize", 8);
            end
        end

        xlim(ax1, [1 N]);

        %% Acción saturada + reward individual
        ax2 = subplot(4, 2, 2*i, "Parent", f);
        cla(ax2);
        hold(ax2, "on");
        grid(ax2, "on");

        plot(ax2, xMotor, prosthesis_position(:, i), "LineWidth", 1.2);
        plot(ax2, xMotor, glove_interp(:, i), "LineWidth", 1.2);

        for j = 1:length(action_indices)
            idx = action_indices(j);
            idx = max(1, min(N, idx));

            action_sat_value = aux_actions2(j, i);

            if ~isnan(action_sat_value)
                plot(ax2, idx, prosthesis_position(idx, i), "rx", ...
                    "MarkerSize", 6);

                text(ax2, idx, prosthesis_position(idx, i), ...
                    sprintf("%d", action_sat_value), ...
                    "VerticalAlignment", "bottom", ...
                    "HorizontalAlignment", "left", ...
                    "Color", "black", ...
                    "FontSize", 8);
            end

            if j <= numel(aux_rewards_individual) && ...
                    ~isempty(aux_rewards_individual{j})

                rewardVec = aux_rewards_individual{j};

                if numel(rewardVec) >= i
                    reward_value = rewardVec(i);

                    if ~isnan(reward_value)
                        text(ax2, idx, prosthesis_position(idx, i), ...
                            sprintf("%.2f", reward_value), ...
                            "VerticalAlignment", "top", ...
                            "HorizontalAlignment", "center", ...
                            "Color", "black", ...
                            "FontSize", 6);
                    end
                end
            end
        end

        xlim(ax2, [1 N]);

        if i == 1
            title(ax1, sprintf("Episode %d - raw action", ...
                this.episodeCounter - 1));

            title(ax2, sprintf("Episode %d - saturated action / reward", ...
                this.episodeCounter - 1));

            legend(ax1, "Prosthesis motor", "Flexion glove", ...
                "Location", "southwest");

            legend(ax2, "Prosthesis motor", "Flexion glove", ...
                "Location", "southwest");

        elseif i == 4
            xlabel(ax1, "Step in episode");
            xlabel(ax2, "Step in episode");
        end
    end

    drawnow;

    %% Guardar
    ep = this.episodeCounter - 1;

    exportgraphics(f, ...
        fullfile(saveDir, sprintf("Eval_Ep_%04d_plot_episode.png", ep)), ...
        "Resolution", 200);

    savefig(f, ...
        fullfile(saveDir, sprintf("Eval_Ep_%04d_plot_episode.fig", ep)));

    close(f);
end

end













% function plot_episode(this)
%     % plot_episode() plots at the end of the episode.
%     %This function graphs the glove signals and the position of the motors,
%     % with their respective actions and rewards.
%     %% Plotting
%     % to faster training not plot or plot not all episode, skipping any other
%     if this.episodeCounter > 1
%         % Path to store the graphics
%         saveDir = 'C:\graficos2\test1';
%         if ~exist(saveDir, 'dir')
%             mkdir(saveDir);
%         end
% 
%         f = figure('Visible', 'on');
% 
%         set(f, 'Units', 'normalized', 'OuterPosition', [0 0 1 1]);
% 
%         % Get the necessary variables
%         aux_1 = this.encoderAdjustedLog(1:this.c);
%         aux_2 = this.flexConvertedLog(1:this.c);
%         aux_actions = this.actionLog(1:this.c, :);
%         aux_actions2 = this.actionSatLog(1:this.c, :);
%         aux_rewards_individual = this.rewardIndividualLog(1:this.c, :); % Getting the individual rewards
% 
%         prosthesis_position = cat(1, aux_1{:});
%         glove_position = cat(1, aux_2{:});
% 
%         % Interpolation of the prosthesis position signal to match the glove position size
%         n_glove = size(glove_position, 1);
%         n_prosthesis = size(prosthesis_position, 1);
% 
%         if n_prosthesis ~= n_glove
%             x_prosthesis = linspace(1, n_glove, n_prosthesis);
%             x_glove = 1:n_glove;
%             prosthesis_position_interp = interp1(x_prosthesis, prosthesis_position, x_glove);
%         else
%             prosthesis_position_interp = prosthesis_position;
%         end
% 
%         % Scaling stock indices to match interpolated indices
%         action_indices = linspace(1, n_glove, size(aux_actions, 1));
% 
%         for i = 1:4
%             ax1 = subplot(4, 2, 2*i-1, "Parent", f);
%             cla(ax1);
%             hold(ax1, "on");
% 
%             plot(ax1, prosthesis_position_interp(:, i), '-', 'MarkerFaceColor', 'b', 'MarkerSize', 2);
%             plot(ax1, glove_position(:, i));
% 
%             for j = 1:length(action_indices)
%                 action_value = aux_actions(j, i);
%                 if ~isnan(action_value)
%                     plot(ax1, action_indices(j), prosthesis_position_interp(round(action_indices(j)), i), 'r.'); % Puntos rojos para las acciones
%                     text(ax1, action_indices(j), prosthesis_position_interp(round(action_indices(j)), i), sprintf('%d', action_value), ...
%                         'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'right', 'FontSize', 11);
%                 end
%             end
%             ax2 = subplot(4, 2, 2*i, "Parent", f);
%             cla(ax2);
%             hold(ax2, "on");
% 
%             plot(ax2, prosthesis_position_interp(:, i), '-', 'MarkerFaceColor', 'b', 'MarkerSize', 2);
%             plot(ax2, glove_position(:, i));
% 
%             for j = 1:length(action_indices)
%                 action_sat_value = aux_actions2(j, i);
%                 if ~isnan(action_sat_value)
%                     plot(ax2, action_indices(j), prosthesis_position_interp(round(action_indices(j)), i), 'rx', 'MarkerSize', 6); % Círculos verdes para las acciones saturadas
%                     text(ax2, action_indices(j), prosthesis_position_interp(round(action_indices(j)), i), sprintf('%d', action_sat_value), ...
%                         'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'left', 'Color', 'black', 'FontSize', 11);
%                 end
%                 reward_value = aux_rewards_individual{j}(i); % Usando rewardIndividualLog
%                 if ~isnan(reward_value)
%                     text(ax2, action_indices(j), prosthesis_position_interp(round(action_indices(j)), i), sprintf('%.2f', reward_value), ...
%                         'VerticalAlignment', 'top', 'HorizontalAlignment', 'center', 'Color', 'black', 'FontSize', 6);
%                 end
%             end
% 
%             if i == 1
%                 title(ax1, sprintf("Episode %d", this.episodeCounter - 1))
%                 title(ax2, sprintf("Episode %d", this.episodeCounter - 1))
%             elseif i == 4
%                 xlabel(ax1, "Step in episode")
%                 xlabel(ax2, "Step in episode")
%             end
%         end
%         drawnow
% 
%         % Save the figure
%         filename = fullfile(saveDir, sprintf('episode_%d.png', this.episodeCounter - 1));
%         saveas(f, filename);
%         fprintf('Saved %s\n', filename);
%         close(f);
%     end
% end
