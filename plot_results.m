%% plot_results.m - Comprehensive CBF comparison analysis
%
% Three methods: Baseline | Nominal Proposed | Robust Proposed
%
% Plots:
%  1. SV & EV velocity        (aspect 1:4.5)
%  2. EV steering angle       (aspect 1:4.5)
%  3. EV acceleration         (aspect 1:4.5)
%  4. Global trajectory — Baseline         (aspect 1:3)
%  5. Global trajectory — Nominal Proposed (aspect 1:3)
%  6. Global trajectory — Robust Proposed  (aspect 1:3)
%  7. CBF values              (aspect 1:4.5)

clc; clear; close all;
fprintf('Generating CBF comparison plots...\n');

%% ========================================================================
%  Aspect ratios
% ========================================================================
fig_h     = 400;
fig_ar_ts = 4.0;   % time-series plots  (1,2,3,7)
fig_ar_tr = 4.0;   % trajectory plots   (4,5,6)
fig_pos_ts = [100, 100, round(fig_ar_ts * fig_h), fig_h];
fig_pos_tr = [100, 100, round(fig_ar_tr * fig_h), fig_h];

%% ========================================================================
%  Paths
% ========================================================================
root_path = fileparts(mfilename('fullpath'));
data_path = fullfile(root_path, 'data', 'log_data');
fig_path  = fullfile(root_path, 'mat_fig');
if ~exist(fig_path, 'dir'), mkdir(fig_path); end

file_base = fullfile(data_path, 'baseline_series.csv');
file_nom  = fullfile(data_path, 'proposed_series.csv');
file_rob  = fullfile(data_path, 'robust_series.csv');
for f = {file_base, file_nom, file_rob}
    if ~isfile(f{1}), error('File not found: %s', f{1}); end
end

%% ========================================================================
%  Obstacle metadata
% ========================================================================
file_meta = fullfile(data_path, 'obstacle_metadata.json');
if isfile(file_meta)
    fid = fopen(file_meta,'r'); raw = fread(fid,'*char')'; fclose(fid);
    M = jsondecode(raw);
    moose_X = M.moose_X;   moose_Y = M.moose_Y;
    r_a_obs = M.moose_r_a; r_b_obs = M.moose_r_b;
    fprintf('[INFO] Loaded obstacle_metadata.json\n');
else
    warning('obstacle_metadata.json not found - using defaults');
    moose_X = NaN; moose_Y = NaN; r_a_obs = 4.5; r_b_obs = 2.5;
end

%% ========================================================================
%  Load tables & extract series
% ========================================================================
T_base = readtable(file_base);
T_nom  = readtable(file_nom);
T_rob  = readtable(file_rob);

SB = extract_series(T_base);
SN = extract_series(T_nom);
SR = extract_series(T_rob);

%% ========================================================================
%  Obstacle fallback & moose CBF
% ========================================================================
if isnan(moose_X)
    moose_X = SB.x_e(1) + 15;
    moose_Y = max(SB.y_e) + 0.1;
end

a_obs = 1/r_a_obs^2;  b_obs = 1/r_b_obs^2;
SB.h_moose = a_obs*(moose_X - SB.x_e).^2 + b_obs*(moose_Y - SB.y_e).^2 - 1;
SN.h_moose = a_obs*(moose_X - SN.x_e).^2 + b_obs*(moose_Y - SN.y_e).^2 - 1;
SR.h_moose = a_obs*(moose_X - SR.x_e).^2 + b_obs*(moose_Y - SR.y_e).^2 - 1;

%% ========================================================================
%  Truncate baseline at crash
% ========================================================================
SB = truncate_at_crash(SB, moose_X - r_a_obs);

%% ========================================================================
%  Style
% ========================================================================
fs        = 25;
fs_legend = 15;

% Legend box minimum width (normalized units, 0-1) — tune per figure
lg_minw_1  = 0.2;   % Plot 1 : Vehicle Velocities
lg_minw_2  = 0.2;   % Plot 2 : EV Steering
lg_minw_3  = 0.2;   % Plot 3 : EV Acceleration
lg_minw_46 = 0.2;   % Plots 4-6: Trajectories
lg_minw_7  = 0.3;   % Plot 7 : CBF Values (longer labels)

set(0,'defaulttextinterpreter','latex');
set(0,'defaultlegendinterpreter','latex');
set(0,'defaultlegendFontSize',fs_legend);

col_base = [0.15  0.40  0.75];   % steel blue   - Baseline
col_nom  = [0.85  0.33  0.10];   % burnt orange - Nominal Proposed
col_rob  = [0.13  0.63  0.30];   % forest green - Robust Proposed

plotlw    = 4.0;
trajlw    = 4.0;
roadlw    = 4.0;
lane_width = 4.0;
veh_w = 1.8; veh_l = 4.5; veh_lw = 3.0;

x_all = [SB.x_e; SN.x_e; SR.x_e; SB.x_s; SN.x_s; SR.x_s];
y_all = [SB.y_e; SN.y_e; SR.y_e; SB.y_s; SN.y_s; SR.y_s];
x_min = -295;  x_max = -260;
y_min = -5;  y_max = 5;
theta_ell = linspace(0,2*pi,100);

%% ========================================================================
%  PLOT 1: Velocity  (1:4.5)
% ========================================================================
v_y_lower = 3;
v_y_upper = 14;
fig1 = figure('Name','Velocity','Color','w','NumberTitle','off');
set(fig1,'Position',fig_pos_ts);
ax1 = gca; hold(ax1,'on');

plot(ax1, SB.t, SB.v_e, ':',  'Color',col_base, 'LineWidth',plotlw,     'DisplayName','EV -- Baseline $~$');
plot(ax1, SB.t, SB.v_s, '-', 'Color',col_base, 'LineWidth',plotlw, 'DisplayName','SV -- Baseline $~$');
plot(ax1, SN.t, SN.v_e, ':',  'Color',col_nom,  'LineWidth',plotlw, 'DisplayName','EV -- Nominal $~$');
plot(ax1, SN.t, SN.v_s, '-', 'Color',col_nom,  'LineWidth',plotlw, 'DisplayName','SV -- Nominal');
plot(ax1, SR.t, SR.v_e, ':',  'Color',col_rob,  'LineWidth',plotlw, 'DisplayName','EV -- Robust');
plot(ax1, SR.t, SR.v_s, '-', 'Color',col_rob,  'LineWidth',plotlw, 'DisplayName','SV -- Robust');

xlabel(ax1,'$t$ [s]'); ylabel(ax1,'$v$ [m/s]'); title(ax1,'Vehicle Velocities');
grid(ax1,'on'); set(ax1,'GridLineStyle','--','GridAlpha',0.3,'LineWidth',roadlw,'FontSize',fs);
ylim(ax1,[v_y_lower, v_y_upper]);
lg1 = legend(ax1,'Location','SouthWest','NumColumns',2,'FontSize',fs_legend);
fit_legend(lg1, lg_minw_1);
print(fig1, fullfile(fig_path,'plot1_velocity'), '-depsc', '-painters');

%% ========================================================================
%  PLOT 2: EV steering  (1:4.5)
% ========================================================================
delta_y_lower = -1;
delta_y_upper = 1;
fig2 = figure('Name','Steering','Color','w','NumberTitle','off');
set(fig2,'Position',fig_pos_ts);
ax2 = gca; hold(ax2,'on');

plot(ax2, SB.t, SB.delta, '-',  'Color',col_base, 'LineWidth',plotlw, 'DisplayName','Baseline');
plot(ax2, SN.t, SN.delta, '--', 'Color',col_nom,  'LineWidth',plotlw, 'DisplayName','Nominal Proposed $~$');
plot(ax2, SR.t, SR.delta, ':',  'Color',col_rob,  'LineWidth',plotlw, 'DisplayName','Robust Proposed $~$');

xlabel(ax2,'$t$ [s]'); ylabel(ax2,'$\delta_e$ [rad]'); title(ax2,'EV Steering Angle');
grid(ax2,'on'); set(ax2,'GridLineStyle','--','GridAlpha',0.3,'LineWidth',roadlw,'FontSize',fs);
ylim(ax2,[delta_y_lower, delta_y_upper]);
lg2 = legend(ax2,'Location','best','FontSize',fs_legend);
fit_legend(lg2, lg_minw_2);
print(fig2, fullfile(fig_path,'plot2_steering'), '-depsc', '-painters');

%% ========================================================================
%  PLOT 3: EV acceleration  (1:4.5)
% ========================================================================
a_y_lower = -0.3;
a_y_upper = 0.3;
fig3 = figure('Name','Acceleration','Color','w','NumberTitle','off');
set(fig3,'Position',fig_pos_ts);
ax3 = gca; hold(ax3,'on');

plot(ax3, SB.t, SB.a_e, '-',  'Color',col_base, 'LineWidth',plotlw, 'DisplayName','Baseline');
plot(ax3, SN.t, SN.a_e, '--', 'Color',col_nom,  'LineWidth',plotlw, 'DisplayName','Nominal Proposed $~$');
plot(ax3, SR.t, SR.a_e, ':',  'Color',col_rob,  'LineWidth',plotlw, 'DisplayName','Robust Proposed $~$');

xlabel(ax3,'$t$ [s]'); ylabel(ax3,'$a_e$ [m/s$^2$]'); title(ax3,'EV Longitudinal Acceleration');
grid(ax3,'on'); set(ax3,'GridLineStyle','--','GridAlpha',0.3,'LineWidth',roadlw,'FontSize',fs);
ylim(ax3,[a_y_lower, a_y_upper]);
lg3 = legend(ax3,'Location','best','FontSize',fs_legend);
fit_legend(lg3, lg_minw_3);
print(fig3, fullfile(fig_path,'plot3_acceleration'), '-depsc', '-painters');

%% ========================================================================
%  PLOTS 4-6: Trajectories  (1:3)
% ========================================================================
fig4 = figure('Name','Traj Baseline','Color','w','NumberTitle','off');
set(fig4,'Position',fig_pos_tr); ax4 = gca; hold(ax4,'on');
draw_traj_panel(ax4, SB, col_base, 'Global Trajectory: Baseline', 'EV Trajectory (Baseline) $~~~~$', fs_legend, lg_minw_46, ...
    x_min,x_max,y_min,y_max,lane_width, ...
    moose_X,moose_Y,r_a_obs,r_b_obs,theta_ell, ...
    veh_w,veh_l,veh_lw,trajlw,roadlw,fs);
drawnow;
print(fig4, fullfile(fig_path,'plot4_trajectory_baseline'), '-depsc', '-painters');

fig5 = figure('Name','Traj Nominal','Color','w','NumberTitle','off');
set(fig5,'Position',fig_pos_tr); ax5 = gca; hold(ax5,'on');
draw_traj_panel(ax5, SN, col_nom, 'Global Trajectory: Nominal Proposed', 'EV Trajectory (Nominal) $~~~~$', fs_legend, lg_minw_46, ...
    x_min,x_max,y_min,y_max,lane_width, ...
    moose_X,moose_Y,r_a_obs,r_b_obs,theta_ell, ...
    veh_w,veh_l,veh_lw,trajlw,roadlw,fs);
drawnow;
print(fig5, fullfile(fig_path,'plot5_trajectory_nominal'), '-depsc', '-painters');

fig6 = figure('Name','Traj Robust','Color','w','NumberTitle','off');
set(fig6,'Position',fig_pos_tr); ax6 = gca; hold(ax6,'on');
draw_traj_panel(ax6, SR, col_rob, 'Global Trajectory: Robust Proposed', 'EV Trajectory (Robust) $~~~~$', fs_legend, lg_minw_46, ...
    x_min,x_max,y_min,y_max,lane_width, ...
    moose_X,moose_Y,r_a_obs,r_b_obs,theta_ell, ...
    veh_w,veh_l,veh_lw,trajlw,roadlw,fs);
drawnow;
print(fig6, fullfile(fig_path,'plot6_trajectory_robust'), '-depsc', '-painters');

%% ========================================================================
%  PLOT 7: CBF values  (1:4.5)
% ========================================================================
cbf_y_lower = -2;
cbf_y_upper = 5;

fig7 = figure('Name','CBF Value','Color','w','NumberTitle','off');
set(fig7,'Position',fig_pos_ts);
ax7 = gca; hold(ax7,'on');

%plot(ax7, SB.t, SB.h_pred,  '-',  'Color',col_base, 'LineWidth',plotlw,     'DisplayName','$h_{\mathrm{pred}}$ -- Baseline');
plot(ax7, SB.t, SB.h_curr,  '--', 'Color',col_base, 'LineWidth',plotlw, 'DisplayName','$H_{\mathrm{SV}}$ -- Baseline');
plot(ax7, SB.t, SB.h_moose, ':',  'Color',col_base, 'LineWidth',plotlw, 'DisplayName','$H_{\mathrm{RU}}$ -- Baseline');

%plot(ax7, SN.t, SN.h_pred,  '-',  'Color',col_nom,  'LineWidth',plotlw, 'DisplayName','$h_{\mathrm{pred}}$ -- Nominal');
plot(ax7, SN.t, SN.h_curr,  '--', 'Color',col_nom,  'LineWidth',plotlw, 'DisplayName','$H_{\mathrm{SV}}$ -- Nominal Proposed $~~$');
plot(ax7, SN.t, SN.h_moose, ':',  'Color',col_nom,  'LineWidth',plotlw, 'DisplayName','$H_{\mathrm{RU}}$ -- Nominal Proposed $~~$');

%plot(ax7, SR.t, SR.h_pred,  '-',  'Color',col_rob,  'LineWidth',plotlw, 'DisplayName','$h_{\mathrm{pred}}$ -- Robust');
plot(ax7, SR.t, SR.h_curr,  '--', 'Color',col_rob,  'LineWidth',plotlw, 'DisplayName','$H_{\mathrm{SV}}$ -- Robust Proposed $~~$');
plot(ax7, SR.t, SR.h_moose, ':',  'Color',col_rob,  'LineWidth',plotlw, 'DisplayName','$H_{\mathrm{RU}}$ -- Robust Proposed $~~$');

t_all = [SB.t; SN.t; SR.t];
plot(ax7, [min(t_all) max(t_all)], [0 0], 'k-', 'LineWidth',3.0, 'HandleVisibility','off');

xlabel(ax7,'$t$ [s]'); ylabel(ax7,'$H(z)$'); title(ax7,'CBF Values ($H > 0$ is safe)');
ylim(ax7,[cbf_y_lower, cbf_y_upper]);
grid(ax7,'on'); set(ax7,'GridLineStyle','--','GridAlpha',0.3,'LineWidth',roadlw,'FontSize',fs);
lg7 = legend(ax7,'Location','best','NumColumns',2,'FontSize',fs_legend);
fit_legend(lg7, lg_minw_7);
lg7.Units = 'normalized';
lg7.Position(1) = lg7.Position(1) + 0.07;
print(fig7, fullfile(fig_path,'plot7_cbf_value'), '-depsc', '-painters');

%% ========================================================================
%  Summary
% ========================================================================
[hb_min, ib]  = min(SB.h_pred);
[hn_min, in_] = min(SN.h_pred);
[hr_min, ir]  = min(SR.h_pred);

fprintf('\n=================================================================\n');
fprintf('Plots saved to: %s\n', fig_path);
fprintf('=================================================================\n');
fprintf('Baseline        : min h_pred = %7.4f  at t = %.2f s\n', hb_min, SB.t(ib));
fprintf('Nominal Proposed: min h_pred = %7.4f  at t = %.2f s\n', hn_min, SN.t(in_));
fprintf('Robust  Proposed: min h_pred = %7.4f  at t = %.2f s\n', hr_min, SR.t(ir));
fprintf('=================================================================\n');

%% ========================================================================
%%  LOCAL FUNCTIONS  —  must appear after all script code in MATLAB
%% ========================================================================

function S = extract_series(T)
% Pull all needed columns from a loaded table into a struct.
    S.t     = T.t;
    S.x_e   = T.x;
    S.y_e   = T.y;
    S.vx_e  = T.vx;
    S.vy_e  = T.vy;
    S.psi   = T.heading;
    S.delta = T.delta;
    S.x_s   = T.x_sv;
    S.y_s   = T.y_sv;
    S.vx_s  = T.vx_sv;
    S.vy_s  = T.vy_sv;

    if ismember('speed', T.Properties.VariableNames)
        S.v_e = T.speed;
    else
        S.v_e = sqrt(S.vx_e.^2 + S.vy_e.^2);
    end
    if ismember('speed_sv', T.Properties.VariableNames)
        S.v_s = T.speed_sv;
    else
        S.v_s = sqrt(S.vx_s.^2 + S.vy_s.^2);
    end
    if ismember('a', T.Properties.VariableNames)
        S.a_e = T.a;
    else
        S.a_e = zeros(size(S.t));
        if numel(S.t) > 1
            dt = diff(S.t);
            S.a_e(2:end) = diff(S.v_e) ./ dt;
            S.a_e(1) = S.a_e(2);
        end
    end

    % SV heading from position differences
    S.psi_s = zeros(size(S.x_s));
    if numel(S.x_s) > 1
        S.psi_s(1:end-1) = atan2(diff(S.y_s), diff(S.x_s));
        S.psi_s(end)     = S.psi_s(end-1);
    end

    S.h_pred = T.sv_H_pred;
    S.h_curr = T.h_curr;
end

% -------------------------------------------------------------------------
function S = truncate_at_crash(S, moose_X)
% Keep only timesteps up to (and including) first EV x >= moose_X (obstacle leading edge).
    n_orig = numel(S.t);          % record original length BEFORE any change
    idx = find(S.x_e > moose_X, 1, 'first');
    if isempty(idx), idx = n_orig; end
    fprintf('[INFO] Baseline truncated at step %d/%d (t=%.2f s, x_e=%.2f m)\n', ...
        idx, n_orig, S.t(idx), S.x_e(idx));
    fnames = fieldnames(S);
    for k = 1:numel(fnames)
        v = S.(fnames{k});
        if isnumeric(v) && numel(v) == n_orig   % compare against ORIGINAL length
            S.(fnames{k}) = v(1:idx);
        end
    end
end

% -------------------------------------------------------------------------
function draw_traj_panel(ax, S, col, ttl, ev_label, fs_legend, lg_minw, ...
        x_min,x_max,y_min,y_max,lane_width, ...
        moose_X,moose_Y,r_a_obs,r_b_obs,theta_ell, ...
        veh_w,veh_l,veh_lw,trajlw,roadlw,fs)
% Bird's-eye trajectory plot for one method.

    % Road lanes
    y_ev0 = S.y_e(1);   % EV initial y (upper lane centre)
    y_sv0 = S.y_s(1);   % SV initial y (lower lane centre)
    y_mid  = 0.5*(y_ev0 + y_sv0);         % lane boundary between them
    half_d = 0.5*abs(y_ev0 - y_sv0);      % half the inter-lane distance
    y_top  = y_ev0 + half_d;              % outer edge of upper lane
    y_bot  = y_sv0 - half_d;              % outer edge of lower lane
    plot(ax,[x_min x_max],[y_top  y_top ],'-','Color',[0.4 0.4 0.4],'LineWidth',2.5,'HandleVisibility','off');
    plot(ax,[x_min x_max],[y_ev0  y_ev0 ],':','Color',[0.4 0.4 0.4],'LineWidth',2.5,'HandleVisibility','off');
    plot(ax,[x_min x_max],[y_mid  y_mid ],'-','Color',[0.4 0.4 0.4],'LineWidth',2.5,'HandleVisibility','off');
    plot(ax,[x_min x_max],[y_sv0  y_sv0 ],':','Color',[0.4 0.4 0.4],'LineWidth',2.5,'HandleVisibility','off');
    plot(ax,[x_min x_max],[y_bot  y_bot ],'-','Color',[0.4 0.4 0.4],'LineWidth',2.5,'HandleVisibility','off');

    % Obstacle ellipse — drawn BEFORE vehicles so cars render on top
    patch(ax, moose_X+r_a_obs*cos(theta_ell), moose_Y+r_b_obs*sin(theta_ell), ...
        'red','FaceAlpha',0.5,'EdgeColor','red','LineWidth',3.0,'HandleVisibility','off');
    plot(ax, moose_X, moose_Y, 'r*', 'MarkerSize',14, 'HandleVisibility','off');

    % Intermediate snapshots every 0.5 s (semi-transparent)
    t_marks = 0.5 : 0.5 : S.t(end) - 0.01;
    for tm = t_marks
        [~, idx] = min(abs(S.t - tm));
        kb = ax.Children;
        draw_veh_cg_steer(S.x_e(idx),S.y_e(idx),S.psi(idx),  veh_w,veh_l,col,veh_lw,S.delta(idx));
        apply_alpha(ax, kb, 0.22);
        kb = ax.Children;
        draw_veh_cg_steer(S.x_s(idx),S.y_s(idx),S.psi_s(idx),veh_w,veh_l,[0 0 0],veh_lw,0.0);
        apply_alpha(ax, kb, 0.22);
    end
    % Start / end snapshots (opaque)
    % Initial snapshot: heading=0, wheels straight (delta=0)
    delta_end = S.delta(end); if isnan(delta_end), delta_end = 0; end
    draw_veh_cg_steer(S.x_e(1),  S.y_e(1),  0,           veh_w,veh_l,col,    veh_lw, 0.0);
    draw_veh_cg_steer(S.x_s(1),  S.y_s(1),  S.psi_s(1),  veh_w,veh_l,[0 0 0],veh_lw, 0.0);
    draw_veh_cg_steer(S.x_e(end),S.y_e(end),S.psi(end),  veh_w,veh_l,col,    veh_lw, delta_end);
    draw_veh_cg_steer(S.x_s(end),S.y_s(end),S.psi_s(end),veh_w,veh_l,[0 0 0],veh_lw, 0.0);

    % Trajectory lines drawn LAST so they render on top of vehicle snapshots
    % (ensures the initial position is not buried under the opaque vehicle body)
    plot(ax, S.x_s, S.y_s, '--', 'Color',[0 0 0],   'LineWidth',trajlw-0.5, 'HandleVisibility','off');
    hev = plot(ax, S.x_e, S.y_e, '-',  'Color',col, 'LineWidth',trajlw);

    axis(ax,'equal');
    xlim(ax,[x_min x_max]); ylim(ax,[y_min y_max]);
    xlabel(ax,'$X$ [m]'); ylabel(ax,'$Y$ [m]'); title(ax,ttl);
    grid(ax,'on');
    set(ax,'GridLineStyle','--','GridAlpha',0.3,'LineWidth',roadlw,'FontSize',fs);
    lg = legend(ax, hev, ev_label, 'Location','none', 'FontSize',fs_legend);
    fit_legend(lg, lg_minw);
    drawnow;
    lg.Units = 'normalized';
    lg.Position(1) = 0.55;   % horizontal: 0=left edge, 1=right edge — tune this
    lg.Position(2) = 0.77;   % vertical:   0=bottom,    1=top        — tune this
end

% -------------------------------------------------------------------------
function apply_alpha(ax, kids_before, alpha_val)
% Set transparency on graphics objects added since snapshot.
    kids_after = ax.Children;
    new_kids   = setdiff(kids_after, kids_before, 'stable');
    for k = 1:numel(new_kids)
        h = new_kids(k);
        if isa(h,'matlab.graphics.primitive.Patch')
            h.FaceAlpha = alpha_val;
            h.EdgeAlpha = alpha_val;
        elseif isprop(h,'Color')
            c = h.Color;
            if numel(c) == 3
                try; h.Color = [c, alpha_val]; catch; end
            end
        end
    end
end

% -------------------------------------------------------------------------
function [Px,Py,boundary_x,boundary_y,plot_body,plot_direction,plot_tire] = ...
        draw_veh_cg_steer(xi,yi,yaw,width,length,color,line_w,steer_angle)
% Draw a vehicle rectangle with CG dot and steered front tyres.

    yaw = yaw - pi/2;
    w = width; l = length;
    x = 0; y = 0;

    CG=[x;y];
    P1=[x+w/2;y-l/2]; P2=[x+w/2;y+l/2]; P3=[x-w/2;y+l/2]; P4=[x-w/2;y-l/2];

    T1_P1=[P1(1)+w/15;P1(2)-l/10+l/5]; T1_P2=[P1(1)+w/15;P1(2)+l/10+l/5];
    T1_P3=[P1(1)-w/15;P1(2)+l/10+l/5]; T1_P4=[P1(1)-w/15;P1(2)-l/10+l/5];
    T1_xy=[P1(1);P1(2)-l/5];

    T2_P1=[P2(1)+w/15;P2(2)-l/10-l/5]; T2_P2=[P2(1)+w/15;P2(2)+l/10-l/5];
    T2_P3=[P2(1)-w/15;P2(2)+l/10-l/5]; T2_P4=[P2(1)-w/15;P2(2)-l/10-l/5];
    T2_xy=[P2(1);P2(2)-l/5];

    T3_P1=[P3(1)+w/15;P3(2)-l/10-l/5]; T3_P2=[P3(1)+w/15;P3(2)+l/10-l/5];
    T3_P3=[P3(1)-w/15;P3(2)+l/10-l/5]; T3_P4=[P3(1)-w/15;P3(2)-l/10-l/5];
    T3_xy=[P3(1);P3(2)-l/5];

    T4_P1=[P4(1)+w/15;P4(2)-l/10+l/5]; T4_P2=[P4(1)+w/15;P4(2)+l/10+l/5];
    T4_P3=[P4(1)-w/15;P4(2)+l/10+l/5]; T4_P4=[P4(1)-w/15;P4(2)-l/10+l/5];

    D_P1=[x+w/2;y+l/4]; D_P2=[x;y+l/2]; D_P3=[x-w/2;y+l/4];

    P_set=[CG P1 P2 P3 P4 T1_P1 T1_P2 T1_P3 T1_P4 ...
               T2_P1 T2_P2 T2_P3 T2_P4 T3_P1 T3_P2 T3_P3 T3_P4 ...
               T4_P1 T4_P2 T4_P3 T4_P4 D_P1 D_P2 D_P3];
    T_set=[T1_xy T2_xy T3_xy];

    R    =[cos(-yaw)          sin(-yaw);         -sin(-yaw)         cos(-yaw)];
    R_str=[cos(-steer_angle)  sin(-steer_angle);  -sin(-steer_angle) cos(-steer_angle)];

    P_set_n = R*P_set;  T_set_n = R*T_set;
    P_set_n(1,:) = P_set_n(1,:)+xi;  P_set_n(2,:) = P_set_n(2,:)+yi;
    T_set_n(1,:) = T_set_n(1,:)+xi;  T_set_n(2,:) = T_set_n(2,:)+yi;

    xx=[P_set_n(1,2:5) P_set_n(1,2)];
    yy=[P_set_n(2,2:5) P_set_n(2,2)];

    P_set_n(:,10:13)=R_str*(P_set_n(:,10:13)-T_set_n(:,2))+T_set_n(:,2);
    P_set_n(:,14:17)=R_str*(P_set_n(:,14:17)-T_set_n(:,3))+T_set_n(:,3);

    Dxx=[P_set_n(1,22:24) P_set_n(1,22)];
    Dyy=[P_set_n(2,22:24) P_set_n(2,22)];

    plot_body      = plot(xx,yy,'LineWidth',line_w,'Color',color); hold on;
                     plot(P_set_n(1,1),P_set_n(2,1),'o','LineWidth',5,'Color',color);
    plot_direction = plot(Dxx,Dyy,'LineWidth',3.0,'Color',color);
    plot_tire      = fill(P_set_n(1,6:9),  P_set_n(2,6:9),  color); hold on;
                     fill(P_set_n(1,10:13),P_set_n(2,10:13),color);
                     fill(P_set_n(1,14:17),P_set_n(2,14:17),color);
                     fill(P_set_n(1,18:21),P_set_n(2,18:21),color);

    Px=P_set_n(1,1); Py=P_set_n(2,1);
    boundary_x=xx;   boundary_y=yy;
end

% -------------------------------------------------------------------------
function fit_legend(lg, minw)
% Force legend wide enough using normalized units (scales correctly with EPS output).
    lg.ItemTokenSize = [20, 9];
    drawnow;
    lg.Units = 'normalized';
    p = lg.Position;
    p(3) = max(p(3), minw);
    % keep it inside the figure
    p(1) = min(p(1), 1 - p(3) - 0.01);
    p(1) = max(p(1), 0.01);
    lg.Location = 'none';
    lg.Position = p;
    drawnow;
end
