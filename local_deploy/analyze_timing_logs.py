"""Read deployment logs and export timing figures; never connects to hardware."""

# ruff: noqa: RUF001

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import html
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("Asia/Shanghai")
BLUE, GREEN, ORANGE, RED, PURPLE = "#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stats(values) -> dict:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(array),
        "mean": float(array.mean()),
        "p50": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def frequency(times) -> float:
    array = np.sort(np.asarray(times, dtype=float))
    array = array[np.isfinite(array)]
    return float((len(array) - 1) / (array[-1] - array[0])) if len(array) > 1 else float("nan")


def local_time(value: float) -> str:
    return datetime.fromtimestamp(value, TZ).strftime("%H:%M:%S.%f")[:-3]


def load_run(run: Path) -> dict:
    # Restarts remain separate. Select the latest inference session, then match
    # the control process by the original capture_ts and the server by its RPCs.
    clients = [(path, read_jsonl(path)) for path in run.glob("terminal4_*/inference.jsonl")]
    if not clients:
        raise ValueError(f"No inference JSONL in {run}")
    client_path, client_events = max(clients, key=lambda item: item[1][0]["unix_s"])
    requests = defaultdict(dict)
    for event in client_events:
        if "request_id" in event:
            requests[event["request_id"]][event["event"]] = event
    if not requests:
        raise ValueError("No inference requests found")
    source_capture = np.array([q["request_start"]["capture_ts"] for q in requests.values()])
    robots = []
    for path in run.glob("terminal2_*/robot_state.csv"):
        action_path = path.with_name(path.name + ".actions.csv")
        if not action_path.exists():
            continue
        actions = pd.read_csv(action_path, float_precision="round_trip").drop_duplicates("action_seq")
        matches = sum(np.min(np.abs(source_capture - value)) < 2e-6 for value in actions.capture_ts_unix)
        robots.append((matches, path, actions))
    if not robots or max(item[0] for item in robots) == 0:
        raise ValueError("No control log shares this client's observation timestamps")
    _, robot_path, actions = max(robots, key=lambda item: item[0])
    robot = pd.read_csv(robot_path, float_precision="round_trip")
    first_observed = robot[robot.action_seq > 0].drop_duplicates("action_seq").set_index("action_seq")
    policies = []
    for path in run.glob("terminal3_*/policy.jsonl"):
        events = read_jsonl(path)
        connections = defaultdict(list)
        for event in events:
            if "connection_id" in event:
                connections[event["connection_id"]].append(event)
        for connection, group in connections.items():
            score = sum(
                event["request_id"] in requests
                and abs(event["unix_s"] - requests[event["request_id"]]["request_start"]["unix_s"]) < 1
                for event in group
                if event["event"] == "infer_begin"
            )
            policies.append((score, path, connection, group, events))
    if not policies or max(item[0] for item in policies) == 0:
        raise ValueError("No policy connection matches this inference session")
    _, policy_path, connection, policy_events, all_policy_events = max(policies, key=lambda item: item[0])
    server_requests = defaultdict(dict)
    for event in policy_events:
        server_requests[event["request_id"]][event["event"]] = event

    rows = []
    for request_id, events in sorted(requests.items()):
        start, result = events["request_start"], events.get("policy_result", {})
        matching = actions[np.abs(actions.capture_ts_unix - start["capture_ts"]) < 2e-6]
        send = events.get("send_start", {})
        if len(matching):
            matching = matching.assign(distance=np.abs(matching.accepted_ts_unix - send.get("unix_s", np.inf)))
            match = matching.sort_values("distance").iloc[0]
            if match.distance > 1:
                matching = matching.iloc[:0]
        accepted = float(match.accepted_ts_unix) if len(matching) else np.nan
        seq = int(match.action_seq) if len(matching) else np.nan
        observed = first_observed.loc[seq] if seq in first_observed.index else None
        server = server_requests.get(request_id, {})
        row = {
            "request_id": request_id,
            "capture_ts": start["capture_ts"],
            "request_ts": start["unix_s"],
            "result_ts": result.get("unix_s", np.nan),
            "server_begin_ts": server.get("infer_begin", {}).get("unix_s", np.nan),
            "server_end_ts": server.get("infer_complete", {}).get("unix_s", np.nan),
            "send_start_ts": send.get("unix_s", np.nan),
            "send_complete_ts": events.get("send_complete", {}).get("unix_s", np.nan),
            "accepted_ts": accepted,
            "action_seq": seq,
            "first_observed_ts": float(observed.capture_ts_unix) if observed is not None else np.nan,
            "client_infer_ms": result.get("infer_ms", np.nan),
            "server_infer_ms": result.get("server_timing", {}).get("infer_ms", np.nan),
            "send_ms": events.get("send_complete", {}).get("send_ms", np.nan),
            "work_ms": events.get("loop_complete", {}).get("work_ms", np.nan),
            "blocked_send_ms": events.get("send_error", {}).get("send_ms", np.nan),
        }
        row["status"] = (
            "已观测控制执行"
            if np.isfinite(row["first_observed_ts"])
            else "控制已接收，未见执行观测"
            if np.isfinite(accepted)
            else "发送阻塞后中断"
            if "send_error" in events
            else "首块过期丢弃"
            if request_id == 1 and row["client_infer_ms"] > 500
            else "本地已入队，未见控制接收"
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    for name, end, begin in (
        ("state_to_request_ms", "request_ts", "capture_ts"),
        ("request_to_result_ms", "result_ts", "request_ts"),
        ("result_to_accept_ms", "accepted_ts", "result_ts"),
        ("accept_to_observation_ms", "first_observed_ts", "accepted_ts"),
        ("state_to_accept_ms", "accepted_ts", "capture_ts"),
        ("state_to_observation_ms", "first_observed_ts", "capture_ts"),
    ):
        frame[name] = (frame[end] - frame[begin]) * 1000
    accepted_frame = frame[frame.accepted_ts.notna()]
    if len(accepted_frame) < 2:
        raise ValueError("At least two accepted requests are needed for a frequency plot")
    observed_frame = accepted_frame[accepted_frame.first_observed_ts.notna()]
    events = read_jsonl(robot_path.with_name(robot_path.name + ".events.jsonl"))
    exception = next((event for event in events if event["event"] == "control_exception"), None)
    meta = next(event for event in client_events if event["event"] == "session_start")
    summary = {
        "run_dir": str(run),
        "client_log": str(client_path),
        "robot_log": str(robot_path),
        "policy_log": str(policy_path),
        "policy_connection": connection,
        "request_count": len(frame),
        "accepted_count": len(accepted_frame),
        "observed_count": len(observed_frame),
        "client_arguments": meta["arguments"],
        "action_horizon_rows": next(
            event["actions_shape"][0] for event in client_events if event["event"] == "policy_result"
        ),
        "camera_config_fps": meta["arguments"]["camera_fps"],
        "camera_fps_measured": False,
        "requested_hz": meta["arguments"]["request_hz"],
        "policy_row_hz": meta["policy_hz"],
        "frequency_hz": {
            name: frequency(accepted_frame[column])
            for name, column in (
                ("input_request", "request_ts"),
                ("model_output", "result_ts"),
                ("control_accept", "accepted_ts"),
            )
        },
        "servo_hz": float(
            (robot.control_tick.iloc[-1] - robot.control_tick.iloc[0])
            / (robot.robot_time_sec.iloc[-1] - robot.robot_time_sec.iloc[0])
        ),
        "telemetry_sample_hz": frequency(robot.capture_ts_unix),
        "latency_ms": {
            key: stats(accepted_frame[key])
            for key in (
                "client_infer_ms",
                "server_infer_ms",
                "send_ms",
                "work_ms",
                "state_to_request_ms",
                "state_to_accept_ms",
                "state_to_observation_ms",
            )
        },
        "interval_ms": {
            name: stats(np.diff(accepted_frame[column]) * 1000)
            for name, column in (("request", "request_ts"), ("output", "result_ts"), ("accept", "accepted_ts"))
        },
        "control_period_ms_sampled": stats(robot.period_sec * 1000),
        "cold_start_infer_ms": float(frame.client_infer_ms.iloc[0]),
        "blocked_send_ms": stats(frame.blocked_send_ms),
        "last_control_sample_ts": float(robot.capture_ts_unix.iloc[-1]),
        "control_exception": exception,
        "normal_stage_mean_ms": {
            key: float(observed_frame[key].mean())
            for key in (
                "state_to_request_ms",
                "request_to_result_ms",
                "result_to_accept_ms",
                "accept_to_observation_ms",
            )
        },
        "model_load_ms": next(
            (event["elapsed_ms"] for event in all_policy_events if event["event"] == "model_load_complete"), None
        ),
        "notes": [
            "Stable statistics use accepted blocks; cold first request and unaccepted post-stop requests are excluded.",
            "First observed execution is a roughly 100 Hz telemetry upper bound, not physical arm response latency.",
            "Camera FPS is configured only; no frame capture/exposure timestamps were logged.",
            "Servo frequency uses control_tick / robot_time; telemetry rows are sampled separately.",
            "A ZMQ send_complete only confirms local enqueue; accept and observed execution are separate events.",
        ],
    }
    native_path = robot_path.with_name(robot_path.name + ".native.csv")
    if native_path.exists():
        native = pd.read_csv(native_path)
        summary["native_interval_ms"] = stats(np.diff(native.time))
    row_max = robot[robot.action_seq > 0].groupby("action_seq").row_before.max()
    summary["max_row_index_per_observed_chunk"] = {str(int(k)): int(v) for k, v in row_max.value_counts().items()}
    return {
        "summary": summary,
        "requests": frame,
        "accepted": accepted_frame,
        "observed": observed_frame,
        "robot": robot,
        "robot_events": events,
    }


def setup_style() -> None:
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#334155",
            "text.color": "#0f172a",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "figure.facecolor": "#f8fafc",
            "axes.facecolor": "white",
            "savefig.facecolor": "#f8fafc",
        }
    )


def save_figure(figure, output: Path, name: str) -> None:
    figure.savefig(output / (name + ".png"), dpi=170, bbox_inches="tight")
    figure.savefig(output / (name + ".svg"), bbox_inches="tight")
    plt.close(figure)


def plot_overview(data: dict, output: Path) -> None:
    s, stable, observed = data["summary"], data["accepted"], data["observed"]
    figure, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    figure.subplots_adjust(top=0.78, bottom=0.11, hspace=0.48, wspace=0.3)
    figure.suptitle("FR3 插孔实验 · 输入 → 模型输出 → 控制执行", x=0.06, ha="left", y=0.98, fontsize=21)
    start, end = stable.request_ts.iloc[[0, -1]]
    experiment_date = datetime.fromtimestamp(start, TZ).strftime("%Y-%m-%d")
    figure.text(
        0.06,
        0.927,
        f"{experiment_date} 北京时间 {local_time(start)}—{local_time(end)}  |  "
        f"接收 {len(stable)} 块，控制执行观测 {len(observed)} 块  |  仅最新一次三端配对",
        color="#475569",
    )
    for x, title, value in (
        (0.06, "实际新预测更新", f"{s['frequency_hz']['model_output']:.3f} Hz"),
        (0.29, "单次推理往返 / 均值", f"{s['latency_ms']['client_infer_ms']['mean']:.1f} ms"),
        (0.53, "状态 → 首次执行抽样 / 均值", f"{s['latency_ms']['state_to_observation_ms']['mean']:.1f} ms"),
        (0.79, "控制回调", f"{s['servo_hz']:.0f} Hz"),
    ):
        figure.text(x, 0.883, title, color="#64748b", fontsize=10)
        figure.text(x, 0.846, value, fontsize=20, weight="bold", color=BLUE)

    ax = axes[0, 0]
    labels = [
        "相机（配置，未测曝光）",
        "状态 / 遥测抽样",
        "输入模型请求",
        "模型输出新块",
        "控制端接收新块",
        "块内动作行（配置）",
        "控制回调（tick / robot time）",
    ]
    values = [
        s["camera_config_fps"],
        s["telemetry_sample_hz"],
        s["frequency_hz"]["input_request"],
        s["frequency_hz"]["model_output"],
        s["frequency_hz"]["control_accept"],
        s["policy_row_hz"],
        s["servo_hz"],
    ]
    colors = ["#94a3b8", PURPLE, BLUE, GREEN, ORANGE, "#94a3b8", "#0f172a"]
    ax.barh(range(len(values)), values, color=colors, height=0.58)
    ax.invert_yaxis()
    ax.set_yticks(range(len(values)), labels, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 2500)
    ax.set_xticks([1, 3, 15, 100, 1000], ["1", "3", "15", "100", "1000"])
    ax.set_xlabel("频率 Hz（对数坐标；灰色为配置值）")
    ax.set_title(
        f"① 各层频率：块更新 {s['frequency_hz']['model_output']:.2f} Hz，控制 {s['servo_hz']:.0f} Hz",
        loc="left",
        pad=14,
    )
    for i, value in enumerate(values):
        ax.text(value * 1.12, i, f"{value:.2f}" if value < 100 else f"{value:.0f}", va="center", fontsize=9)

    ax = axes[0, 1]
    stages = s["normal_stage_mean_ms"]
    names = ["状态采样 → 请求", "请求 → 模型输出（含网络）", "输出 → 控制接收", "接收 → 首次执行抽样"]
    stage_values = list(stages.values())
    left = 0
    for label, value, color in zip(names, stage_values, [PURPLE, BLUE, ORANGE, GREEN], strict=True):
        ax.barh([0], [value], left=left, color=color, height=0.4, label=f"{label}：{value:.2f} ms")
        if value > 10:
            ax.text(left + value / 2, 0, f"{value:.1f} ms", ha="center", va="center", color="white", weight="bold")
        left += value
    ax.set_xlim(0, 130)
    ax.set_ylim(-1.4, 0.6)
    ax.set_yticks([])
    ax.set_xlabel(f"同一队列 {len(observed)} 个已观测执行块的平均时延 / ms")
    ax.set_title(f"② 状态到首次控制观测：平均 {left:.1f} ms", loc="left", pad=14)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.015), frameon=False, fontsize=9, borderaxespad=0)
    ax.text(
        0.02,
        0.96,
        "最后一段包含 0–10 ms 抽样等待；不是物理运动响应延迟",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color="#64748b",
    )

    ax = axes[1, 0]
    t = stable.request_ts - start
    for key, label, color in (
        ("server_infer_ms", "服务端完整推理", BLUE),
        ("state_to_accept_ms", "状态 → 控制接收", ORANGE),
        ("state_to_observation_ms", "状态 → 首次执行抽样", GREEN),
    ):
        ax.plot(t, stable[key], label=label, color=color, linewidth=1.2, alpha=0.9)
    ax.set_ylim(50, 140)
    ax.set_title("③ 稳定阶段延迟：冷启动与停机后请求单独统计", loc="left", pad=12)
    ax.set(xlabel="相对首次正常请求时间 / s", ylabel="延迟 / ms")
    ax.legend(loc="upper left", fontsize=8, ncol=1, frameon=False)
    ax.grid(alpha=0.16)

    ax = axes[1, 1]
    for column, label, color in (
        ("request_ts", "输入请求", BLUE),
        ("result_ts", "模型输出", GREEN),
        ("accepted_ts", "控制接收", ORANGE),
    ):
        ax.plot(t.iloc[1:], np.diff(stable[column]) * 1000, label=label, color=color, linewidth=1, alpha=0.8)
    period = 1000 / s["requested_hz"]
    ax.axhline(
        period, color="#64748b", linestyle="--", linewidth=1, label=f"{s['requested_hz']:g} Hz = {period:.2f} ms"
    )
    all_intervals = np.concatenate(
        [np.diff(stable[column]) * 1000 for column in ("request_ts", "result_ts", "accepted_ts")]
    )
    ax.set(
        xlabel="相对首次正常请求时间 / s",
        ylabel="相邻更新间隔 / ms",
        ylim=(min(all_intervals) - 15, max(all_intervals) + 15),
    )
    ax.set_title(f"④ 更新周期维持约 {period:.0f} ms", loc="left", pad=12)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=0.16)
    figure.text(
        0.06,
        0.035,
        f"首次推理 {s['cold_start_infer_ms'] / 1000:.3f} s：过期丢弃，未混入稳定值。  "
        f"模型每块 {s['action_horizon_rows']} 行 / {s['policy_row_hz']:g} Hz；新块到达后替换余下预测，不能把每秒预测行数当作控制频率。",
        fontsize=10,
    )
    save_figure(figure, output, "chain_timing")


def plot_events(data: dict, output: Path) -> None:
    frame, s = data["requests"], data["summary"]
    first = frame.iloc[0]
    stop = s["last_control_sample_ts"]
    error = s["control_exception"]["ts_unix"] if s["control_exception"] else stop
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), gridspec_kw={"height_ratios": [1, 1.65]})
    fig.subplots_adjust(top=0.87, bottom=0.12, hspace=0.62, left=0.13, right=0.95)
    fig.suptitle("启动与停止阶段 · 逐事件时间对齐", x=0.06, y=0.98, ha="left", fontsize=21)
    fig.text(0.06, 0.92, f"同一实验 {Path(s['run_dir']).name}  |  冷启动、正常推理、反射停止分别显示", color="#475569")
    ax = axes[0]
    origin = first.capture_ts
    for y, a, b, color, label in (
        (2, first.capture_ts, first.request_ts, PURPLE, "输入状态等待"),
        (1, first.request_ts, first.result_ts, BLUE, f"首次推理 {first.client_infer_ms / 1000:.3f} s"),
    ):
        ax.barh(y, b - a, left=a - origin, height=0.46, color=color)
        ax.text(max(a - origin + 0.08, 0.15), y, label, va="center", color="white" if y == 1 else PURPLE)
    ax.scatter(first.send_complete_ts - origin, 0, color=RED, marker="x", s=90)
    ax.text(
        first.send_complete_ts - origin - 0.2, 0.15, "发送时状态已过期 → 控制端丢弃", ha="right", color=RED, fontsize=10
    )
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["首块发送 / 丢弃", "模型首次请求", "状态输入"],
        xlabel="相对首个输入状态采样 / s",
        ylim=(-0.5, 2.6),
        xlim=(0, (first.send_complete_ts - origin) * 1.1),
    )
    ax.set_title(f"① 首次推理 {first.client_infer_ms / 1000:.2f} 秒，首块状态：{first.status}", loc="left", pad=12)
    ax.grid(axis="x", alpha=0.16)
    ax = axes[1]
    end = frame[frame.request_id >= frame[frame.first_observed_ts.notna()].request_id.max() - 1]
    stages = [
        ("request_ts", "输入模型", BLUE),
        ("result_ts", "模型输出", GREEN),
        ("send_complete_ts", "本地 ZMQ 入队", PURPLE),
        ("accepted_ts", "控制端接收", ORANGE),
        ("first_observed_ts", "首次控制执行抽样", "#0f172a"),
    ]
    for y, (column, _, color) in enumerate(stages):
        valid = end[end[column].notna()]
        ax.scatter(valid[column] - stop, np.full(len(valid), y), color=color, s=50, zorder=4)
        for row in valid.itertuples():
            ax.text(
                getattr(row, column) - stop,
                y - 0.17,
                f"#{row.request_id}",
                fontsize=8,
                ha="center",
                va="top",
                color=color,
            )
    blocked = frame[frame.blocked_send_ms.notna()]
    if len(blocked):
        row = blocked.iloc[0]
        x = row.send_start_ts - stop
        ax.annotate(
            f"#{int(row.request_id)} send 开始阻塞\n等待 {row.blocked_send_ms / 1000:.3f} s 后被 Ctrl+C 中断",
            xy=(x, 2),
            xytext=(x + 0.05, 3.25),
            arrowprops={"arrowstyle": "->", "color": RED},
            color=RED,
            fontsize=10,
        )
    ax.axvline(0, color="#64748b", linestyle="--", linewidth=1)
    ax.axvline(error - stop, color=RED, linestyle="--", linewidth=1)
    ax.text(-0.025, -0.92, f"最后控制抽样\n{local_time(stop)}", ha="right", va="top", fontsize=9, color="#64748b")
    ax.text(
        error - stop + 0.025, -0.92, f"cartesian_reflex 被记录\n{local_time(error)}", va="top", fontsize=9, color=RED
    )
    ax.set(
        yticks=range(5),
        yticklabels=[name for _, name, _ in stages],
        ylim=(4.65, -1.0),
        xlim=(-0.85, 1.65),
        xlabel="相对最后控制状态抽样 / s",
    )
    ax.set_title("② 控制停止后模型仍输出：入队、接收与执行是三个不同事件", loc="left", pad=15)
    ax.grid(axis="x", alpha=0.16)
    fig.text(
        0.06,
        0.035,
        "最后抽样不是精确反射触发时刻。没有控制执行观测的块不计作已执行；控制停止后状态时间戳冻结，随后 ZMQ 发送阻塞。",
        fontsize=10,
    )
    save_figure(fig, output, "chain_events")


def write_html(data: dict, output: Path) -> None:
    s = data["summary"]
    rows = json.loads(data["requests"].to_json(orient="records", double_precision=15))
    svg = (output / "chain_timing.svg").read_text()
    svg = svg[svg.index("<svg") :]
    svg2 = (output / "chain_events.svg").read_text()
    svg2 = svg2[svg2.index("<svg") :]
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>FR3 链路频率与延迟</title><style>
body{font:16px/1.6 system-ui,'Noto Sans CJK SC',sans-serif;color:#0f172a;background:#f1f5f9;margin:0}
main{max-width:1250px;margin:24px auto;padding:20px}h1{font-size:30px}a{color:#2563eb}
section{background:white;padding:24px;margin:22px 0;border:1px solid #e2e8f0;border-radius:14px}
.figure svg{width:100%;height:auto}select{font:inherit;padding:6px;max-width:100%}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #e2e8f0;text-align:left}
.muted{color:#64748b}.callout{border-left:4px solid #2563eb;padding-left:15px}#detail-svg{width:100%;min-height:160px}
</style><main><h1>FR3 输入 → 模型输出 → 控制执行</h1>
<p class="muted">实验 __RUN__ · __DATE__ 北京时间 · 完全离线报告，无需网络</p>
<p class="callout">正常新预测约 <b>__OUTPUT_HZ__ Hz</b>，单次推理往返约 <b>__INFER_MS__ ms</b>，控制回调 <b>__SERVO_HZ__ Hz</b>。
状态到首次执行抽样约 <b>__OBS_MS__ ms</b>，含约 100 Hz 日志抽样等待，不能作为物理机械响应延迟。</p>
<p><a href="chain_timing.png">下载总览 PNG</a> · <a href="chain_events.png">下载事件图 PNG</a> ·
<a href="requests.csv">逐请求 CSV</a> · <a href="summary.json">统计 JSON</a> · <a href="链路频率与延迟分析.md">完整分析</a></p>
<section class="figure">__SVG__</section>
<section><h2>逐请求查看</h2><p class="muted">可查看首块冷启动、正常请求和停止后的请求。
缺少控制观测不等于日志证明该动作已执行。</p>
<label>请求 <select id="request-select"></select></label> <label><input type="checkbox" id="normal-only">仅显示有执行观测的请求</label>
<p id="detail-summary"></p><svg id="detail-svg" viewBox="0 0 1050 190"></svg>
<table><thead><tr><th>阶段</th><th>相对输入状态采样 / ms</th><th>北京时间</th></tr></thead><tbody id="detail-body"></tbody></table></section>
<section class="figure">__SVG2__</section>
<section><h2>统计口径</h2><p>稳定延迟与频率使用已接收的__ACCEPTED__块；首次执行抽样统计使用__OBSERVED__块。
首个请求约__COLD_S__秒，状态为“__FIRST_STATUS__”，不混入正常值。控制停止后的本地入队也不计作执行。</p>
<p>相机__CAMERA_FPS__ fps仅配置值；未记录曝光时间。__ROW_HZ__ Hz为块内动作行时间尺度，__OUTPUT_HZ__ Hz为预测块更新，
__TELEMETRY_HZ__ Hz为遥测抽样，__SERVO_HZ__ Hz为控制回调。不能用每秒预测的动作行数当作机械臂控制频率。</p>
<p class="muted">源文件：__SOURCES__</p></section></main>
<script>const rows=__ROWS__;
const select=document.getElementById('request-select'), normal=document.getElementById('normal-only');
const stages=[['capture_ts','状态采样','#7c3aed'],['request_ts','发起推理','#2563eb'],['result_ts','模型输出','#059669'],
['send_complete_ts','本地入队','#7c3aed'],['accepted_ts','控制接收','#d97706'],['first_observed_ts','首次控制抽样','#0f172a']];
function clock(t){return new Intl.DateTimeFormat('zh-CN',{timeZone:'Asia/Shanghai',hour:'2-digit',minute:'2-digit',second:'2-digit',fractionalSecondDigits:3,hour12:false}).format(new Date(t*1000))}
function fill(){const old=select.value;select.innerHTML='';rows.filter(r=>!normal.checked||r.first_observed_ts!==null).forEach(r=>{
const o=document.createElement('option');o.value=r.request_id;o.textContent='#'+r.request_id+' · '+r.status;select.appendChild(o)});
if([...select.options].some(o=>o.value===old))select.value=old;render()}
function render(){const r=rows.find(r=>r.request_id===Number(select.value));if(!r)return;
document.getElementById('detail-summary').textContent='#'+r.request_id+' · '+r.status+' · 推理往返 '+r.client_infer_ms.toFixed(2)+' ms';
const points=stages.map(([key,name,color])=>({name,color,time:r[key],dt:r[key]===null?null:(r[key]-r.capture_ts)*1000}));
document.getElementById('detail-body').innerHTML=points.map(p=>'<tr><td>'+p.name+'</td><td>'+(p.dt===null?'无记录':p.dt.toFixed(3))+'</td><td>'+(p.time===null?'—':clock(p.time))+'</td></tr>').join('');
const max=Math.max(1,...points.filter(p=>p.dt!==null).map(p=>p.dt)), scale=800/max;
document.getElementById('detail-svg').innerHTML='<line x1="180" y1="165" x2="1000" y2="165" stroke="#cbd5e1"/>'+
points.map((p,i)=>'<text x="5" y="'+(23+i*25)+'" font-size="13">'+p.name+'</text>'+(p.dt===null?
'<text x="185" y="'+(23+i*25)+'" fill="#94a3b8" font-size="13">无记录</text>':
'<rect x="180" y="'+(9+i*25)+'" width="'+Math.max(2,p.dt*scale)+'" height="16" rx="3" fill="'+p.color+'"><title>'+p.name+': '+p.dt.toFixed(3)+' ms</title></rect>')).join('')+
'<text x="180" y="185" font-size="12">0 ms</text><text x="930" y="185" font-size="12">'+max.toFixed(1)+' ms</text>'}
select.onchange=render;normal.onchange=fill;fill();</script></html>"""
    document = (
        document.replace("__RUN__", html.escape(Path(s["run_dir"]).name))
        .replace("__SVG__", svg)
        .replace("__SVG2__", svg2)
    )
    document = document.replace(
        "__SOURCES__", "<br>".join(html.escape(s[key]) for key in ("client_log", "policy_log", "robot_log"))
    )
    document = document.replace("__ROWS__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/"))
    substitutions = {
        "__DATE__": datetime.fromtimestamp(data["accepted"].request_ts.iloc[0], TZ).strftime("%Y-%m-%d"),
        "__OUTPUT_HZ__": f"{s['frequency_hz']['model_output']:.3f}",
        "__INFER_MS__": f"{s['latency_ms']['client_infer_ms']['mean']:.1f}",
        "__SERVO_HZ__": f"{s['servo_hz']:.0f}",
        "__OBS_MS__": f"{s['latency_ms']['state_to_observation_ms']['mean']:.1f}",
        "__ACCEPTED__": str(s["accepted_count"]),
        "__OBSERVED__": str(s["observed_count"]),
        "__COLD_S__": f"{s['cold_start_infer_ms'] / 1000:.3f}",
        "__FIRST_STATUS__": data["requests"].status.iloc[0],
        "__CAMERA_FPS__": str(s["camera_config_fps"]),
        "__ROW_HZ__": f"{s['policy_row_hz']:g}",
        "__TELEMETRY_HZ__": f"{s['telemetry_sample_hz']:.2f}",
    }
    for token, value in substitutions.items():
        document = document.replace(token, html.escape(value))
    (output / "timing_report.html").write_text(document)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = (args.run_dir or ROOT / "logs" / (ROOT / "logs/.active_run").read_text().strip()).resolve()
    output = args.output_dir or ROOT / "tmp/analysis" / run.name
    output.mkdir(parents=True, exist_ok=True)
    data = load_run(run)
    setup_style()
    data["requests"].to_csv(output / "requests.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(data["summary"], ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    plot_overview(data, output)
    plot_events(data, output)
    write_html(data, output)
    print(output.resolve())
    print(json.dumps(data["summary"], ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
