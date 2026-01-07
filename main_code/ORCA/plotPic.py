import matplotlib
import matplotlib.pyplot as pyplot
from matplotlib.path import Path
import matplotlib.patches as patches
from matplotlib.patches import Polygon
import matplotlib.cm as cmx
import matplotlib.colors as colors
import numpy as np
import matplotlib.pyplot as plt
import random
import json


def get_cmap(N):
    '''Returns a function that maps each index in 0, 1, ... N-1 to a distinct RGB color.'''
    color_norm = colors.Normalize(vmin=0, vmax=N - 1)
    scalar_map = cmx.ScalarMappable(norm=color_norm, cmap='hsv')

    def map_index_to_rgb_color(index):
        return scalar_map.to_rgba(index)

    return map_index_to_rgb_color


def visualize_traj_dynamic(agents, obs_info, goals, boundary, name, swarm, time, opts=None, **flags):

    # ========================= 1) Switch & Style Parameters =========================
    cfg = {
        # 绘制开关
        'show_grid': True,
        'show_obs': True,
        'show_agents': True,
        'show_vel': True,
        'show_goals': True,
        'show_paths': True,
        'show_time': True,
        'show_boundary_box': False,
        'show_ids': False,

        # Rendering/Styling
        'backend_agg': True,
        'antialias': True,
        'dpi': 300,
        'figsize': (7, 10),
        'grid_linestyle': '--',
        'grid_alpha': 0.7,

        # Color/Style
        'cmap_name': 'Set3',       # tab20 / Set3 / tab10 等
        'obs_face': 'palegreen',
        'obs_edge': 'darkgreen',
        'obs_lw': 2.0,
        'obs_alpha': 1.0,

        'robot_edge_color': 'black',
        'robot_edge_lw': 0.8,
        'robot_alpha': 0.9,

        'arrow_head_w': 0.5,
        'arrow_head_len': 1.0,
        'arrow_alpha': 0.8,

        'path_lw': 1.4,
        'path_alpha': 0.9,

        # Boundary/Extension
        'pad_x': 0,
        'pad_y_low': 0,
        'pad_y_high': 3,
    }

    if opts is not None:
        cfg.update(opts)
    if flags:
        cfg.update(flags)

    # ========================= 2) Backend and Global matplotlib Settings =========================
    if cfg['backend_agg']:
        matplotlib.use('Agg')
    if cfg['antialias']:
        matplotlib.rcParams['path.simplify'] = True
        matplotlib.rcParams['path.simplify_threshold'] = 1.0
    matplotlib.rcParams['figure.dpi'] = cfg['dpi']

    # ========================= 3) 工具函数 =========================
    def _get_cmap(n, name):
        return plt.cm.get_cmap(name, max(3, int(n) if n and n > 0 else 3))

    def _color_i(cmap_obj, i):
        return cmap_obj(i % cmap_obj.N)

    def _goal_xy(g):
        if hasattr(g, 'x_') and hasattr(g, 'y_'):
            return float(g.x_), float(g.y_)
        if hasattr(g, 'x') and hasattr(g, 'y'):
            return float(g.x), float(g.y)
        if isinstance(g, (tuple, list)) and len(g) >= 2:
            return float(g[0]), float(g[1])
        return None

    # ========================= 4) Canvas and Axis =========================
    figure = plt.figure(figsize=cfg['figsize'])
    ax = figure.add_subplot(1, 1, 1)
    if cfg['show_grid']:
        ax.grid(True, linestyle=cfg['grid_linestyle'], alpha=cfg['grid_alpha'])

    # cmap = _get_cmap(len(agents), cfg['cmap_name'])
    cmap = get_cmap(len(agents))

    # ========================= 5) Obstacles =========================
    if cfg['show_obs']:
        for vertices in obs_info:
            try:
                vv = np.asarray(vertices, dtype=float)
                if vv.ndim == 2 and vv.shape[0] >= 3:
                    poly = patches.Polygon(
                        vv,
                        facecolor=cfg['obs_face'],
                        edgecolor=cfg['obs_edge'],
                        linewidth=cfg['obs_lw'],
                        fill=True,
                        alpha=cfg['obs_alpha'],
                        zorder=2
                    )
                    ax.add_patch(poly)
            except Exception:
                pass

    # ========================= 6) Robot, Speed ​​Arrow, Target Point, Path =========================
    for i in range(len(agents)):
        a = agents[i]

        # Robot Existence Check
        agent_exist = getattr(a, 'agent_exist_', True)
        if not agent_exist:
            continue

        # Location and radius
        pos = getattr(a, 'position_', None)
        rad = float(getattr(a, 'radius_', 0.5))
        if pos is None or not (hasattr(pos, 'x_') and hasattr(pos, 'y_')):
            continue

        xi, yi = float(pos.x_), float(pos.y_)
        # ci = _color_i(cmap, i)
        ci = cmap(i)

        # Robot Entity
        if cfg['show_agents']:
            robot = patches.Circle(
                (xi, yi),
                radius=rad,
                facecolor=ci,
                edgecolor=cfg['robot_edge_color'],
                linewidth=cfg['robot_edge_lw'],
                ls='solid',
                alpha=cfg['robot_alpha'],
                zorder=3
            )
            ax.add_patch(robot)

        if cfg['show_ids']:
            ax.text(xi, yi, str(i), fontsize=9, color='black', ha='center', va='center', zorder=5)

        # Speed Arrow
        if cfg['show_vel']:
            vel = getattr(a, 'velocity_', None)
            if vel is not None and hasattr(vel, 'x_') and hasattr(vel, 'y_'):
                vx, vy = float(vel.x_), float(vel.y_)
                scale = 0.5
                ax.arrow(xi, yi, vx * scale, vy * scale, head_width=0.3, head_length=1, fc=cmap(i),
                         ec=cmap(i), alpha=0.8)

        # goals
        if cfg['show_goals'] and i < len(goals):
            gxy = _goal_xy(goals[i])
            if gxy is not None:
                ax.plot([gxy[0]], [gxy[1]], '*', color='gray', markersize=2, linewidth=1.0, zorder=4)
                # ax.plot([gxy[0]], [gxy[1]], '*', color=ci, markersize=8, linewidth=3.0, zorder=4)

        # path
        if cfg['show_paths'] and hasattr(swarm, 'des_path_pos') and i < len(swarm.des_path_pos):
            path = swarm.des_path_pos[i]
            if path is not None and len(path) >= 2:
                try:
                    path = np.asarray(path, dtype=float)
                    ax.plot(path[:, 0], path[:, 1], '-', color=ci, linewidth=cfg['path_lw'],
                            alpha=cfg['path_alpha'], zorder=2)
                except Exception:
                    pass

    # ========================= 7) Time Text ==========================
    if cfg['show_time'] and (time is not None):
        ax.text(boundary[0][1] - 5, boundary[1][1] - 2,
                f'$t={float(time):.1f}\\,\\mathrm{{s}}$',
                fontsize=16, fontweight='bold', ha='right', va='top', zorder=6)

    # ========================= 8) Coordinate Axes and Boundaries =========================
    ax.set_aspect('equal')
    ax.set_xlim(boundary[0][0] - cfg['pad_x'], boundary[0][1] + cfg['pad_x'] - 1)
    ax.set_ylim(boundary[1][0] - cfg['pad_y_low'], boundary[1][1] + cfg['pad_y_high'])

    if cfg['show_boundary_box']:
        bx0, bx1 = boundary[0][0], boundary[0][1]
        by0, by1 = boundary[1][0], boundary[1][1]
        rect = patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0,
                                 fill=False, edgecolor='gray', linewidth=1.5, linestyle='--', zorder=1)
        ax.add_patch(rect)

    # ========================= 9) Save/Clean =========================
    if name:
        # os.makedirs(os.path.dirname(name), exist_ok=True)
        plt.savefig(name, dpi=cfg['dpi'], bbox_inches='tight')

    plt.cla()
    plt.close(figure)
    return figure