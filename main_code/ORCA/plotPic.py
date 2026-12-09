import matplotlib
from matplotlib import cm, colors, patches, pyplot as plt
import numpy as np


_DEFAULT_PLOT_OPTIONS = {
    "show_grid": True,
    "show_obs": True,
    "show_agents": True,
    "show_vel": True,
    "show_goals": True,
    "show_paths": True,
    "show_time": True,
    "show_boundary_box": False,
    "show_ids": False,
    "backend_agg": True,
    "antialias": True,
    "dpi": 300,
    "figsize": (7, 10),
    "grid_linestyle": "--",
    "grid_alpha": 0.7,
    "obs_face": "palegreen",
    "obs_edge": "darkgreen",
    "obs_lw": 2.0,
    "obs_alpha": 1.0,
    "robot_edge_color": "black",
    "robot_edge_lw": 0.8,
    "robot_alpha": 0.9,
    "path_lw": 1.4,
    "path_alpha": 0.9,
    "pad_x": 0,
    "pad_y_low": 0,
    "pad_y_high": 3,
}


def get_cmap(N):
    """Return a function that maps each robot index to an HSV color."""
    color_norm = colors.Normalize(vmin=0, vmax=N - 1)
    color_map = cm.ScalarMappable(norm=color_norm, cmap="hsv")

    def color_for_index(index):
        return color_map.to_rgba(index)

    return color_for_index


def _goal_coordinates(goal):
    if hasattr(goal, "x_") and hasattr(goal, "y_"):
        return float(goal.x_), float(goal.y_)
    if hasattr(goal, "x") and hasattr(goal, "y"):
        return float(goal.x), float(goal.y)
    if isinstance(goal, (tuple, list)) and len(goal) >= 2:
        return float(goal[0]), float(goal[1])
    return None


def _draw_obstacles(axis, obstacles, options):
    for vertices in obstacles:
        try:
            polygon = np.asarray(vertices, dtype=float)
        except (TypeError, ValueError):
            continue
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            continue
        axis.add_patch(patches.Polygon(
            polygon,
            facecolor=options["obs_face"],
            edgecolor=options["obs_edge"],
            linewidth=options["obs_lw"],
            fill=True,
            alpha=options["obs_alpha"],
            zorder=2,
        ))


def _draw_robots(axis, agents, goals, paths, options):
    color_for_index = get_cmap(len(agents))
    for robot_id, agent in enumerate(agents):
        if not getattr(agent, "agent_exist_", True):
            continue

        position = getattr(agent, "position_", None)
        radius = float(getattr(agent, "radius_", 0.5))
        if not (hasattr(position, "x_") and hasattr(position, "y_")):
            continue

        x, y = float(position.x_), float(position.y_)
        color = color_for_index(robot_id)
        if options["show_agents"]:
            axis.add_patch(patches.Circle(
                (x, y),
                radius=radius,
                facecolor=color,
                edgecolor=options["robot_edge_color"],
                linewidth=options["robot_edge_lw"],
                ls="solid",
                alpha=options["robot_alpha"],
                zorder=3,
            ))

        if options["show_ids"]:
            axis.text(x, y, str(robot_id), fontsize=9, color="black", ha="center", va="center", zorder=5)

        if options["show_vel"]:
            velocity = getattr(agent, "velocity_", None)
            if hasattr(velocity, "x_") and hasattr(velocity, "y_"):
                axis.arrow(
                    x, y, float(velocity.x_) * 0.5, float(velocity.y_) * 0.5,
                    head_width=0.3, head_length=1, fc=color, ec=color, alpha=0.8,
                )

        if options["show_goals"] and robot_id < len(goals):
            goal = _goal_coordinates(goals[robot_id])
            if goal is not None:
                axis.plot([goal[0]], [goal[1]], "*", color="gray", markersize=2, linewidth=1.0, zorder=4)

        if options["show_paths"] and paths is not None and robot_id < len(paths):
            path = paths[robot_id]
            if path is None or len(path) < 2:
                continue
            try:
                points = np.asarray(path, dtype=float)
            except (TypeError, ValueError):
                continue
            if points.ndim == 2 and points.shape[1] >= 2:
                axis.plot(
                    points[:, 0], points[:, 1], "-", color=color, linewidth=options["path_lw"],
                    alpha=options["path_alpha"], zorder=2,
                )


def visualize_traj_dynamic(agents, obs_info, goals, boundary, name, swarm, time, opts=None, **flags):
    """Save a simulation snapshot with active robots and their remaining paths."""
    options = _DEFAULT_PLOT_OPTIONS.copy()
    if opts is not None:
        options.update(opts)
    options.update(flags)

    if options["backend_agg"]:
        matplotlib.use("Agg")
    if options["antialias"]:
        matplotlib.rcParams["path.simplify"] = True
        matplotlib.rcParams["path.simplify_threshold"] = 1.0
    matplotlib.rcParams["figure.dpi"] = options["dpi"]

    figure = plt.figure(figsize=options["figsize"])
    try:
        axis = figure.add_subplot(1, 1, 1)
        if options["show_grid"]:
            axis.grid(True, linestyle=options["grid_linestyle"], alpha=options["grid_alpha"])
        if options["show_obs"]:
            _draw_obstacles(axis, obs_info, options)
        _draw_robots(axis, agents, goals, getattr(swarm, "des_path_pos", None), options)

        x_bounds, y_bounds = boundary
        if options["show_time"] and time is not None:
            axis.text(
                x_bounds[1] - 5, y_bounds[1] - 2, f"$t={float(time):.1f}\\,\\mathrm{{s}}$",
                fontsize=16, fontweight="bold", ha="right", va="top", zorder=6,
            )

        axis.set_aspect("equal")
        axis.set_xlim(x_bounds[0] - options["pad_x"], x_bounds[1] + options["pad_x"] - 1)
        axis.set_ylim(y_bounds[0] - options["pad_y_low"], y_bounds[1] + options["pad_y_high"])
        if options["show_boundary_box"]:
            axis.add_patch(patches.Rectangle(
                (x_bounds[0], y_bounds[0]), x_bounds[1] - x_bounds[0], y_bounds[1] - y_bounds[0],
                fill=False, edgecolor="gray", linewidth=1.5, linestyle="--", zorder=1,
            ))

        if name:
            figure.savefig(name, dpi=options["dpi"], bbox_inches="tight")
        axis.clear()
    finally:
        plt.close(figure)
    return figure
