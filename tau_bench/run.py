# Copyright Sierra

import json
import random
import threading
import traceback
from math import comb
import multiprocessing
from typing import List, Dict, Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tau_bench.envs import get_env
from tau_bench.agents.base import Agent
from tau_bench.types import EnvRunResult, RunConfig
from litellm import provider_list
from tau_bench.envs.user import UserStrategy


def _safe_load_results(path: Path) -> List[Dict[str, Any]]:
    try:
        with path.open("r") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _collect_run_results(
    log_dir: Path, target_files: list[Path] | None = None
) -> tuple[
    list[str],
    list[str],
    dict[str, dict[int, float]],
    list[int],
    dict[str, dict[int, list[float]]],
    dict[str, list[float]],
]:
    run_keys: list[str] = []
    display_labels: list[str] = []
    run_results: dict[str, dict[int, float]] = {}
    all_tasks: set[int] = set()
    success_progress_per_run: dict[str, dict[int, list[float]]] = {}
    overall_accuracy_per_run: dict[str, list[float]] = {}
    if not log_dir.exists():
        return (
            run_keys,
            display_labels,
            run_results,
            [],
            success_progress_per_run,
            overall_accuracy_per_run,
        )
    if target_files:
        json_files = [p for p in target_files if p.exists() and p.is_file()]
    else:
        json_files = sorted(
            [p for p in log_dir.glob("*.json") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
        )
    for file_path in json_files:
        data = _safe_load_results(file_path)
        if not data:
            continue
        trials: dict[int, dict[int, float]] = {}
        for entry in data:
            task_id = entry.get("task_id")
            reward = entry.get("reward")
            trial_index = entry.get("trial", 0)
            if not isinstance(task_id, int):
                continue
            try:
                reward_val = float(reward)
            except (TypeError, ValueError):
                continue
            trials.setdefault(int(trial_index), {})[task_id] = reward_val
            all_tasks.add(task_id)
        if not trials:
            continue
        stem = file_path.stem
        sorted_trials = sorted(trials.items(), key=lambda item: item[0])
        multi_trial = len(sorted_trials) > 1
        per_task_outcomes: dict[int, list[float]] = {}
        overall_history: list[float] = []
        for idx, (trial_num, rewards_map) in enumerate(sorted_trials):
            run_key = f"{stem}__trial{trial_num}"
            if multi_trial:
                display_label = f"T{trial_num + 1}"
            else:
                display_label = stem.split("_")[-1] if "_" in stem else stem
            run_keys.append(run_key)
            display_labels.append(display_label)
            run_results[run_key] = rewards_map
            for task_id, reward_val in rewards_map.items():
                per_task_outcomes.setdefault(task_id, []).append(reward_val)
            if rewards_map:
                overall_history.append(sum(rewards_map.values()) / len(rewards_map))
        progress_for_run: dict[int, list[float]] = {}
        for task_id, outcomes in per_task_outcomes.items():
            successes = 0
            attempts = 0
            progress: list[float] = []
            for reward_val in outcomes:
                attempts += 1
                if reward_val >= 1.0 - 1e-6:
                    successes += 1
                progress.append(successes / attempts)
            progress_for_run[task_id] = progress
        if progress_for_run:
            success_progress_per_run[stem] = progress_for_run
        if overall_history:
            overall_accuracy_per_run[stem] = overall_history
    return (
        run_keys,
        display_labels,
        run_results,
        sorted(all_tasks),
        success_progress_per_run,
        overall_accuracy_per_run,
    )


def _value_to_color(val: float | None) -> str:
    if val is None:
        return "#d9d9d9"
    return "#1a9641" if val >= 0.5 else "#d7191c"


def _value_to_text(val: float | None) -> str:
    if val is None:
        return "-"
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}"


def _write_heatmap_svg(
    task_ids: list[int],
    run_keys: list[str],
    display_labels: list[str],
    run_results: dict[str, dict[int, float]],
    output_path: Path,
) -> None:
    if not task_ids or not run_keys:
        return
    cell_w = 60
    cell_h = 18
    margin_left = 150
    margin_right = 60
    margin_top = 80
    margin_bottom = 40
    width = margin_left + margin_right + cell_w * len(run_keys)
    height = margin_top + margin_bottom + cell_h * len(task_ids)
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20" font-family="Arial">Task accuracy per run</text>',
        f'<text x="{width/2}" y="55" text-anchor="middle" font-size="14" font-family="Arial">Green = correct, Red = incorrect, Gray = missing</text>',
    ]
    for j, label in enumerate(display_labels):
        trimmed = label[:20]
        x = margin_left + j * cell_w + cell_w / 2
        y = margin_top - 20
        lines.append(
            f'<text x="{x}" y="{y}" text-anchor="middle" font-size="12" font-family="Arial" transform="rotate(45 {x} {y})">{trimmed}</text>'
        )
    for i, task_id in enumerate(task_ids):
        y = margin_top + i * cell_h
        label = str(task_id)
        lines.append(
            f'<text x="{margin_left - 10}" y="{y + cell_h/2 + 4}" text-anchor="end" font-size="12" font-family="Arial">{label}</text>'
        )
        for j, run_key in enumerate(run_keys):
            x = margin_left + j * cell_w
            reward = run_results.get(run_key, {}).get(task_id)
            color = _value_to_color(reward)
            text_val = _value_to_text(reward)
            lines.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{x + cell_w/2}" y="{y + cell_h/2 + 4}" text-anchor="middle" font-size="12" font-family="Arial">{text_val}</text>'
            )
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_average_line_svg(
    task_ids: list[int],
    run_keys: list[str],
    run_results: dict[str, dict[int, float]],
    output_svg: Path,
    summary_path: Path,
) -> None:
    per_task_values: dict[int, list[float]] = {task_id: [] for task_id in task_ids}
    for run_key in run_keys:
        mapping = run_results.get(run_key, {})
        for task_id in task_ids:
            val = mapping.get(task_id)
            if val is not None:
                per_task_values.setdefault(task_id, []).append(val)
    items = [(task_id, vals) for task_id, vals in per_task_values.items() if vals]
    if not items:
        return
    items.sort(key=lambda item: item[0])
    margin_left = 100
    margin_right = 60
    margin_top = 60
    margin_bottom = 80
    spacing = 35
    count = len(items)
    plot_width = spacing * (count - 1) if count > 1 else 1
    width = margin_left + margin_right + plot_width
    height = margin_top + margin_bottom + 400
    plot_height = height - margin_top - margin_bottom

    def y_to_svg(val: float) -> float:
        val = max(0.0, min(1.0, val))
        return margin_top + (1 - val) * plot_height

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20" font-family="Arial">Per-task average accuracy</text>',
    ]
    x_axis_y = margin_top + plot_height
    lines.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{x_axis_y}" stroke="#000000" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{margin_left}" y1="{x_axis_y}" x2="{margin_left + plot_width}" y2="{x_axis_y}" stroke="#000000" stroke-width="1"/>'
    )
    for val in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = y_to_svg(val)
        lines.append(
            f'<line x1="{margin_left - 5}" y1="{y}" x2="{margin_left}" y2="{y}" stroke="#000000" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{margin_left - 10}" y="{y + 4}" text-anchor="end" font-size="12" font-family="Arial">{val:.2f}</text>'
        )
    point_coords: list[tuple[float, float, int, float]] = []
    for idx, (task_id, vals) in enumerate(items):
        avg = sum(vals) / len(vals)
        x = margin_left + (idx * spacing if count > 1 else 0)
        y = y_to_svg(avg)
        point_coords.append((x, y, task_id, avg))
        label_x = x
        label_y = x_axis_y + 20
        lines.append(
            f'<text x="{label_x}" y="{label_y}" text-anchor="middle" font-size="10" font-family="Arial" transform="rotate(45 {label_x} {label_y})">{task_id}</text>'
        )
    polyline_points = " ".join(f"{x},{y}" for x, y, _, _ in point_coords)
    lines.append(
        f'<polyline points="{polyline_points}" fill="none" stroke="#1f77b4" stroke-width="2"/>'
    )
    for x, y, task_id, avg in point_coords:
        lines.append(
            f'<circle cx="{x}" cy="{y}" r="4" fill="#1f77b4" stroke="#ffffff" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{x}" y="{y - 10}" text-anchor="middle" font-size="10" font-family="Arial" fill="#333333">{avg:.2f}</text>'
        )
    lines.append(
        f'<text x="{margin_left - 60}" y="{margin_top + plot_height/2}" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 {margin_left - 60} {margin_top + plot_height/2})">Average accuracy</text>'
    )
    lines.append(
        f'<text x="{margin_left + plot_width/2}" y="{height - 20}" text-anchor="middle" font-size="14" font-family="Arial">Task ID</text>'
    )
    lines.append("</svg>")
    output_svg.write_text("\n".join(lines), encoding="utf-8")
    summary_data = {str(task_id): round(sum(vals) / len(vals), 3) for task_id, vals in items}
    summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")


def _write_success_progress_svg(
    success_progress: dict[int, list[float]],
    output_svg: Path,
    output_json: Path,
) -> None:
    if not success_progress:
        return

    max_trials = max((len(values) for values in success_progress.values()), default=0)
    if max_trials == 0:
        return

    margin_left = 100
    margin_right = 160
    margin_top = 60
    margin_bottom = 80
    spacing = 60
    width = margin_left + margin_right + spacing * max(max_trials - 1, 0)
    height = margin_top + margin_bottom + 360
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    def x_coord(trial_index: int) -> float:
        if max_trials == 1:
            return margin_left + plot_width / 2
        return margin_left + (trial_index / (max_trials - 1)) * plot_width

    def y_coord(rate: float) -> float:
        rate = max(0.0, min(1.0, rate))
        return margin_top + (1 - rate) * plot_height

    color_palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20" font-family="Arial">Task success rate over attempts</text>',
    ]

    x_axis_y = margin_top + plot_height
    lines.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{x_axis_y}" stroke="#000000" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{margin_left}" y1="{x_axis_y}" x2="{margin_left + plot_width}" y2="{x_axis_y}" stroke="#000000" stroke-width="1"/>'
    )

    for rate in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = y_coord(rate)
        lines.append(
            f'<line x1="{margin_left - 5}" y1="{y}" x2="{margin_left}" y2="{y}" stroke="#000000" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{margin_left - 10}" y="{y + 4}" text-anchor="end" font-size="12" font-family="Arial">{rate:.2f}</text>'
        )

    for trial_index in range(max_trials):
        x = x_coord(trial_index)
        lines.append(
            f'<line x1="{x}" y1="{x_axis_y}" x2="{x}" y2="{x_axis_y + 5}" stroke="#000000" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{x}" y="{x_axis_y + 20}" text-anchor="middle" font-size="12" font-family="Arial">#{trial_index + 1}</text>'
        )

    legend_x = margin_left + plot_width + 20
    legend_y = margin_top + 10
    legend_line_height = 20

    sorted_tasks = sorted(success_progress.items(), key=lambda item: item[0])
    for idx, (task_id, rates) in enumerate(sorted_tasks):
        color = color_palette[idx % len(color_palette)]
        x_points = []
        y_points = []
        for trial_index, rate in enumerate(rates):
            x_points.append(x_coord(trial_index))
            y_points.append(y_coord(rate))
        point_pairs = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(x_points, y_points))
        lines.append(
            f'<polyline points="{point_pairs}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        for x, y, rate in zip(x_points, y_points, rates):
            lines.append(
                f'<circle cx="{x}" cy="{y}" r="3.5" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{x}" y="{y - 8}" text-anchor="middle" font-size="10" font-family="Arial" fill="{color}">{rate:.2f}</text>'
            )
        legend_y_pos = legend_y + idx * legend_line_height
        lines.append(
            f'<line x1="{legend_x}" y1="{legend_y_pos}" x2="{legend_x + 20}" y2="{legend_y_pos}" stroke="{color}" stroke-width="2"/>'
        )
        lines.append(
            f'<text x="{legend_x + 24}" y="{legend_y_pos + 4}" font-size="12" font-family="Arial" fill="#000000">Task {task_id}</text>'
        )

    lines.append(
        f'<text x="{margin_left - 60}" y="{margin_top + plot_height/2}" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 {margin_left - 60} {margin_top + plot_height/2})">Success rate</text>'
    )
    lines.append(
        f'<text x="{margin_left + plot_width/2}" y="{height - 20}" text-anchor="middle" font-size="14" font-family="Arial">Attempt number</text>'
    )
    lines.append("</svg>")

    output_svg.write_text("\n".join(lines), encoding="utf-8")
    output_json.write_text(
        json.dumps({str(task_id): [round(val, 4) for val in vals] for task_id, vals in success_progress.items()}, indent=2),
        encoding="utf-8",
    )


def _write_overall_progress_svg(
    overall_progress: list[float],
    output_svg: Path,
    output_json: Path,
) -> None:
    if not overall_progress:
        return

    margin_left = 100
    margin_right = 120
    margin_top = 60
    margin_bottom = 80
    spacing = 80
    count = len(overall_progress)
    width = margin_left + margin_right + spacing * max(count - 1, 1)
    height = margin_top + margin_bottom + 360
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    def x_coord(index: int) -> float:
        if count == 1:
            return margin_left + plot_width / 2
        return margin_left + (index / (count - 1)) * plot_width

    def y_coord(rate: float) -> float:
        rate = max(0.0, min(1.0, rate))
        return margin_top + (1 - rate) * plot_height

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20" font-family="Arial">Overall accuracy per trial</text>',
    ]

    x_axis_y = margin_top + plot_height
    lines.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{x_axis_y}" stroke="#000000" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{margin_left}" y1="{x_axis_y}" x2="{margin_left + plot_width}" y2="{x_axis_y}" stroke="#000000" stroke-width="1"/>'
    )

    for rate in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = y_coord(rate)
        lines.append(
            f'<line x1="{margin_left - 5}" y1="{y}" x2="{margin_left}" y2="{y}" stroke="#000000" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{margin_left - 10}" y="{y + 4}" text-anchor="end" font-size="12" font-family="Arial">{rate:.2f}</text>'
        )

    x_points = []
    y_points = []
    for index, rate in enumerate(overall_progress):
        x_points.append(x_coord(index))
        y_points.append(y_coord(rate))
        lines.append(
            f'<line x1="{x_points[-1]}" y1="{x_axis_y}" x2="{x_points[-1]}" y2="{x_axis_y + 5}" stroke="#000000" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{x_points[-1]}" y="{x_axis_y + 20}" text-anchor="middle" font-size="12" font-family="Arial">Trial {index + 1}</text>'
        )

    points_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(x_points, y_points))
    lines.append(
        f'<polyline points="{points_str}" fill="none" stroke="#1f77b4" stroke-width="2"/>'
    )
    for x, y, rate in zip(x_points, y_points, overall_progress):
        lines.append(
            f'<circle cx="{x}" cy="{y}" r="4" fill="#1f77b4" stroke="#ffffff" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{x}" y="{y - 10}" text-anchor="middle" font-size="10" font-family="Arial" fill="#1f77b4">{rate:.2f}</text>'
        )

    lines.append(
        f'<text x="{margin_left - 60}" y="{margin_top + plot_height/2}" text-anchor="middle" font-size="14" font-family="Arial" transform="rotate(-90 {margin_left - 60} {margin_top + plot_height/2})">Accuracy</text>'
    )
    lines.append(
        f'<text x="{margin_left + plot_width/2}" y="{height - 20}" text-anchor="middle" font-size="14" font-family="Arial">Trial number</text>'
    )
    lines.append("</svg>")

    output_svg.write_text("\n".join(lines), encoding="utf-8")
    output_json.write_text(
        json.dumps([round(val, 4) for val in overall_progress], indent=2),
        encoding="utf-8",
    )

def _update_result_plots(log_dir: str, focus_file: Path | None = None) -> None:
    try:
        target_files = [focus_file] if focus_file is not None else None
        (
            run_keys,
            display_labels,
            run_results,
            task_ids,
            success_progress_per_run,
            overall_accuracy_per_run,
        ) = _collect_run_results(Path(log_dir), target_files)
        if not run_keys or not task_ids:
            return
        plots_dir = Path(log_dir) / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        heatmap_path = plots_dir / "task_accuracy_per_run.svg"
        line_path = plots_dir / "task_accuracy_average_line.svg"
        summary_path = plots_dir / "task_accuracy_summary.json"
        _write_heatmap_svg(task_ids, run_keys, display_labels, run_results, heatmap_path)
        _write_average_line_svg(task_ids, run_keys, run_results, line_path, summary_path)
        success_svg = plots_dir / "task_success_progress.svg"
        success_json = plots_dir / "task_success_progress.json"
        success_data: dict[int, list[float]] = {}
        if success_progress_per_run:
            # select the run with the most data points
            _, success_data = max(
                success_progress_per_run.items(),
                key=lambda item: max((len(vals) for vals in item[1].values()), default=0),
            )
        _write_success_progress_svg(success_data, success_svg, success_json)

        overall_svg = plots_dir / "overall_accuracy_progress.svg"
        overall_json = plots_dir / "overall_accuracy_progress.json"
        overall_data: list[float] = []
        if overall_accuracy_per_run:
            _, overall_data = max(
                overall_accuracy_per_run.items(),
                key=lambda item: len(item[1]),
            )
        _write_overall_progress_svg(overall_data, overall_svg, overall_json)
    except Exception as exc:
        print(f"⚠️ Failed to update plots: {exc}")

def run(config: RunConfig) -> List[EnvRunResult]:
    assert config.env in ["retail", "airline"], "Only retail and airline envs are supported"
    assert config.model_provider in provider_list, "Invalid model provider"
    assert config.user_model_provider in provider_list, "Invalid user model provider"
    assert config.agent_strategy in ["tool-calling", "act", "react", "few-shot"], "Invalid agent strategy"
    assert config.task_split in ["train", "test", "dev"], "Invalid task split"
    assert config.user_strategy in [item.value for item in UserStrategy], "Invalid user strategy"
    summary_provider = config.summary_model_provider or config.model_provider
    assert summary_provider in provider_list, "Invalid summary model provider"
    config.summary_model_provider = summary_provider

    random.seed(config.seed)
    timestamp = datetime.now()
    date_str = timestamp.strftime("%m%d")
    time_str = timestamp.strftime("%H%M%S")
    model_name = config.model.split("/")[-1] if config.model else "unknown-model"
    user_model_name = (
        config.user_model.split("/")[-1] if config.user_model else "unknown-user-model"
    )
    if config.task_ids and len(config.task_ids) > 0:
        task_descriptor = "tasks-" + "-".join(str(task_id) for task_id in config.task_ids)
    else:
        end_label = "end" if config.end_index == -1 else str(config.end_index)
        task_descriptor = f"range_{config.start_index}-{end_label}"
    repeat_descriptor = (
        f"repeat-{config.num_trials}" if config.repeat_per_task else f"trials-{config.num_trials}"
    )
    base_log_dir = Path(config.log_dir)
    base_log_dir.mkdir(parents=True, exist_ok=True)
    folder_name = f"{date_str}_{task_descriptor}_{repeat_descriptor}_{time_str}"
    run_dir = base_log_dir / folder_name
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # fall back to unique suffix if the directory already exists
        fallback_name = f"{folder_name}_{timestamp.strftime('%f')}"
        run_dir = base_log_dir / fallback_name
        run_dir.mkdir(parents=True, exist_ok=False)
    ckpt_filename = (
        f"{config.agent_strategy}-{model_name}-{config.temperature}"
        f"_{task_descriptor}_user-{user_model_name}-{config.user_strategy}.json"
    )
    ckpt_path_obj = run_dir / ckpt_filename
    ckpt_path = str(ckpt_path_obj)

    print(f"Loading user with strategy: {config.user_strategy}")
    env = get_env(
        config.env,
        user_strategy=config.user_strategy,
        user_model=config.user_model,
        user_provider=config.user_model_provider,
        task_split=config.task_split,
        user_temperature=config.user_temperature,
    )
    agent = agent_factory(
        tools_info=env.tools_info,
        wiki=env.wiki,
        config=config,
    )
    end_index = (
        len(env.tasks) if config.end_index == -1 else min(config.end_index, len(env.tasks))
    )
    results: List[EnvRunResult] = []
    lock = multiprocessing.Lock()
    plots_lock = multiprocessing.Lock()
    per_thread_memories: Dict[int, List[str]] = {}
    per_thread_memory_counts: Dict[int, int] = {}

    if config.task_ids and len(config.task_ids) > 0:
        base_task_indices = list(config.task_ids)
        print(f"Running tasks {base_task_indices} (checkpoint path: {ckpt_path})")
    else:
        base_task_indices = list(range(config.start_index, end_index))
        print(
            f"Running tasks {config.start_index} to {end_index} (checkpoint path: {ckpt_path})"
        )

    def _run(idx: int, trial_num: int) -> EnvRunResult:
        thread_id = threading.get_ident()
        with lock:
            current_memories = (
                list(per_thread_memories.get(thread_id, []))
                if config.enable_memory_summaries
                else []
            )
            saved_memory_count = (
                per_thread_memory_counts.get(thread_id, 0)
                if config.enable_memory_summaries
                else 0
            )
        summaries_enabled_for_task = config.enable_task_summaries
        if config.enable_memory_summaries and saved_memory_count >= 20:
            summaries_enabled_for_task = False
        isolated_env = get_env(
            config.env,
            user_strategy=config.user_strategy,
            user_model=config.user_model,
            task_split=config.task_split,
            user_provider=config.user_model_provider,
            task_index=idx,
            user_temperature=config.user_temperature,
        )

        print(f"Running task {idx} (trial {trial_num})")
        solve_result = None
        try:
            solve_result = agent.solve(
                env=isolated_env,
                task_index=idx,
                memories=current_memories,
                summaries_enabled=summaries_enabled_for_task,
            )
            result = EnvRunResult(
                task_id=idx,
                reward=solve_result.reward,
                info=solve_result.info,
                traj=solve_result.messages,
                trial=trial_num,
            )
        except Exception as e:
            result = EnvRunResult(
                task_id=idx,
                reward=0.0,
                info={"error": str(e), "traceback": traceback.format_exc()},
                traj=[],
                trial=trial_num,
            )
        print(
            "✅" if result.reward == 1 else "❌",
            f"task_id={idx}",
            result.info,
        )
        print("-----")
        info_dict = result.info if isinstance(result.info, dict) else None
        summaries = info_dict.get("summaries") if info_dict else None
        new_memory_items: List[str] = []
        if summaries:
            for summary_entry in summaries:
                status = summary_entry.get("status")
                if (
                    isinstance(summary_entry, dict)
                    and summary_entry.get("type") == "task"
                    and status in {"failure", "success"}
                    and isinstance(summary_entry.get("summary"), str)
                ):
                    new_memory_items.append(summary_entry["summary"])
        should_update_plots = False
        with lock:
            data = []
            if ckpt_path_obj.exists():
                with ckpt_path_obj.open("r") as f:
                    data = json.load(f)
            with ckpt_path_obj.open("w") as f:
                json.dump(data + [result.model_dump()], f, indent=2)
            should_update_plots = True
            if config.enable_memory_summaries and new_memory_items:
                current_count = per_thread_memory_counts.get(thread_id, 0)
                if current_count < 20:
                    available = max(0, 20 - current_count)
                    if available:
                        memories_list = per_thread_memories.setdefault(thread_id, [])
                        to_add = new_memory_items[-available:]
                        memories_list.extend(to_add)
                        per_thread_memory_counts[thread_id] = current_count + len(to_add)
        if should_update_plots:
            with plots_lock:
                _update_result_plots(run_dir, ckpt_path_obj)
        return result

    if config.repeat_per_task:
        if config.shuffle:
            random.shuffle(base_task_indices)

        def _run_task_with_repeats(task_idx: int) -> List[EnvRunResult]:
            thread_id = threading.get_ident()
            if config.enable_memory_summaries:
                with lock:
                    per_thread_memories[thread_id] = []
                    per_thread_memory_counts[thread_id] = 0
            task_results: List[EnvRunResult] = []
            for trial_num in range(config.num_trials):
                task_results.append(_run(task_idx, trial_num))
            return task_results

        with ThreadPoolExecutor(max_workers=config.max_concurrency) as executor:
            for task_results in executor.map(_run_task_with_repeats, base_task_indices):
                results.extend(task_results)
    else:
        for trial_num in range(config.num_trials):
            idxs = list(base_task_indices)
            if config.shuffle:
                random.shuffle(idxs)

            def _run_idx(task_idx: int) -> EnvRunResult:
                return _run(task_idx, trial_num)

            with ThreadPoolExecutor(max_workers=config.max_concurrency) as executor:
                res = list(executor.map(_run_idx, idxs))
            results.extend(res)

    display_metrics(results)

    with ckpt_path_obj.open("w") as f:
        json.dump([result.model_dump() for result in results], f, indent=2)
        print(f"\n📄 Results saved to {ckpt_path}\n")
    with plots_lock:
        _update_result_plots(run_dir, ckpt_path_obj)
    return results


def agent_factory(
    tools_info: List[Dict[str, Any]], wiki, config: RunConfig
) -> Agent:
    summarizer_kwargs = dict(
        summary_model=config.summary_model,
        summary_provider=config.summary_model_provider,
        summary_effort=config.summary_effort,
        enable_summaries=config.enable_task_summaries,
    )
    if config.agent_strategy == "tool-calling":
        # native tool calling
        from tau_bench.agents.tool_calling_agent import ToolCallingAgent

        return ToolCallingAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    elif config.agent_strategy == "act":
        # `act` from https://arxiv.org/abs/2210.03629
        from tau_bench.agents.chat_react_agent import ChatReActAgent

        return ChatReActAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            use_reasoning=False,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    elif config.agent_strategy == "react":
        # `react` from https://arxiv.org/abs/2210.03629
        from tau_bench.agents.chat_react_agent import ChatReActAgent

        return ChatReActAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            use_reasoning=True,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    elif config.agent_strategy == "few-shot":
        from tau_bench.agents.few_shot_agent import FewShotToolCallingAgent
        assert config.few_shot_displays_path is not None, "Few shot displays path is required for few-shot agent strategy"
        with open(config.few_shot_displays_path, "r") as f:
            few_shot_displays = [json.loads(line)["messages_display"] for line in f]

        return FewShotToolCallingAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            few_shot_displays=few_shot_displays,
            temperature=config.temperature,
            **summarizer_kwargs,
        )
    else:
        raise ValueError(f"Unknown agent strategy: {config.agent_strategy}")


def display_metrics(results: List[EnvRunResult]) -> None:
    def is_successful(reward: float) -> bool:
        return (1 - 1e-6) <= reward <= (1 + 1e-6)

    num_trials = len(set([r.trial for r in results]))
    rewards = [r.reward for r in results]
    avg_reward = sum(rewards) / len(rewards)
    # c from https://arxiv.org/pdf/2406.12045
    c_per_task_id: dict[int, int] = {}
    for result in results:
        if result.task_id not in c_per_task_id:
            c_per_task_id[result.task_id] = 1 if is_successful(result.reward) else 0
        else:
            c_per_task_id[result.task_id] += 1 if is_successful(result.reward) else 0
    pass_hat_ks: dict[int, float] = {}
    for k in range(1, num_trials + 1):
        sum_task_pass_hat_k = 0
        for c in c_per_task_id.values():
            sum_task_pass_hat_k += comb(c, k) / comb(num_trials, k)
        pass_hat_ks[k] = sum_task_pass_hat_k / len(c_per_task_id)
    print(f"🏆 Average reward: {avg_reward}")
    print("📈 Pass^k")
    for k, pass_hat_k in pass_hat_ks.items():
        print(f"  k={k}: {pass_hat_k}")
