"""Compare logged commands and measured joints without connecting to the robot."""

# ruff: noqa: RUF001

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from analyze_timing_logs import BLUE
from analyze_timing_logs import GREEN
from analyze_timing_logs import ORANGE
from analyze_timing_logs import RED
from analyze_timing_logs import ROOT
from analyze_timing_logs import load_run
from analyze_timing_logs import save_figure
from analyze_timing_logs import setup_style
from analyze_timing_logs import stats
from matplotlib import pyplot as plt
import numpy as np


def vector(frame, prefix):
    return frame[[f"{prefix}_{i}" for i in range(7)]].to_numpy()


def metrics(frame):
    error = vector(frame, "q") - vector(frame, "q_d")
    before = vector(frame, "target_q_before_rate_limit") - vector(frame, "previous_sent_q")
    sent = vector(frame, "sent_q") - vector(frame, "previous_sent_q")
    before /= frame.period_sec.to_numpy()[:, None]
    sent /= frame.period_sec.to_numpy()[:, None]
    return {
        "n": len(frame),
        "max_joint_error_rad": stats(np.max(np.abs(error), axis=1)),
        "max_joint_error_deg": stats(np.rad2deg(np.max(np.abs(error), axis=1))),
        "joint_error_abs_p95_rad": np.percentile(np.abs(error), 95, axis=0).tolist(),
        "joint_error_rms_rad": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "velocity_error_l2_rad_s": stats(np.linalg.norm(vector(frame, "dq") - vector(frame, "dq_d"), axis=1)),
        "before_limiter_velocity_l2_rad_s": stats(np.linalg.norm(before, axis=1)),
        "after_limiter_velocity_l2_rad_s": stats(np.linalg.norm(sent, axis=1)),
        "limiter_difference_over_0p001_rad_s_fraction": float((np.max(np.abs(before - sent), axis=1) > 0.001).mean()),
        "previous_sent_vs_internal_desired_abs_rad": stats(
            np.abs(vector(frame, "previous_sent_q") - vector(frame, "q_d")).ravel()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    data = load_run(run)
    robot, events = data["robot"], data["robot_events"]
    active = robot[(robot.action_seq > 0) & (robot.trajectory_active == 1)]
    grasp = next(event["ts_unix"] for event in events if event["event"] == "gripper_command_finished")
    post = active[active.capture_ts_unix >= grasp]
    idle = robot[robot.action_seq == 0]
    result = {
        "source": data["summary"]["robot_log"],
        "active": metrics(active),
        "post_grasp": metrics(post),
        "idle": metrics(idle),
        "last_second": metrics(active[active.capture_ts_unix >= active.capture_ts_unix.iloc[-1] - 1]),
        "q_d_definition": "Desired joint position echoed in RobotState; q is measured joint position.",
        "sent_q_definition": "New command generated in this callback, not a same-tick physical tracking target.",
        "tcp_tracking_measured": False,
        "tcp_limit": "Cartesian impedance; joint differences can include redundancy/compliance. Desired TCP was not logged.",
    }
    output = ROOT / "tmp/analysis" / run.name
    output.mkdir(parents=True, exist_ok=True)
    (output / "action_tracking.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    setup_style()
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    figure.subplots_adjust(top=0.83, bottom=0.12, hspace=0.43, wspace=0.28)
    figure.suptitle("模型动作执行核验 · 下发目标与实际运动", x=0.07, y=0.98, ha="left", fontsize=21)
    figure.text(
        0.07,
        0.925,
        f"控制进程：{Path(result['source']).parent.name}  |  q：实际关节角；q_d：机器人内部期望角",
        color="#475569",
    )
    figure.text(
        0.07,
        0.875,
        f"动作执行段最大关节误差 P95：{result['active']['max_joint_error_deg']['p95']:.2f}°   |   "
        f"抓取命令成功后 P95：{result['post_grasp']['max_joint_error_deg']['p95']:.2f}°   |   TCP 位姿到位程度尚未测量",
        color=RED,
        fontsize=13,
    )
    origin = active.capture_ts_unix.iloc[0]
    x = active.capture_ts_unix - origin
    joint = int(np.argmax(np.abs(vector(active, "q")[-1] - vector(active, "q_d")[-1])))
    joint_name = f"J{joint + 1}"
    ax = axes[0, 0]
    ax.plot(x, active[f"q_d_{joint}"], color=BLUE, label=f"{joint_name} 内部期望角 q_d")
    ax.plot(x, active[f"q_{joint}"], color=ORANGE, label=f"{joint_name} 实际角 q")
    ax.set_title(f"① 第 {joint + 1} 关节：期望与实际角度", loc="left")
    ax.set_ylabel("关节角 / rad")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    error = np.rad2deg(np.max(np.abs(vector(active, "q") - vector(active, "q_d")), axis=1))
    ax.plot(x, error, color=RED, linewidth=1.3)
    p95_error = result["active"]["max_joint_error_deg"]["p95"]
    ax.axhline(p95_error, color="#64748b", linestyle="--", label=f"P95 = {p95_error:.2f}°")
    ax.set_title("② 每个时刻取七关节最大绝对误差", loc="left")
    ax.set_ylabel("max |q − q_d| / 度")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 0]
    sent_velocity = (vector(active, "sent_q") - vector(active, "previous_sent_q")) / active.period_sec.to_numpy()[
        :, None
    ]
    ax.plot(x, active[f"filtered_velocity_{joint}"], color=BLUE, linewidth=1, label="EMA 后速度")
    ax.plot(x, sent_velocity[:, joint], color=GREEN, linewidth=1, label="限速后软件速度")
    ax.plot(x, active[f"dq_{joint}"], color=ORANGE, linewidth=1, label="实际速度 dq")
    ax.set_title(f"③ 第 {joint + 1} 关节：滤波、限速与实际速度", loc="left")
    ax.set_ylabel("速度 / rad/s")
    ax.legend(frameon=False, fontsize=9, ncol=1)

    ax = axes[1, 1]
    ax.plot(x, active.O_F_ext_hat_K_2, color=RED, linewidth=1.2)
    ax.set_title(f"④ Z 外力估计：末值 {active.O_F_ext_hat_K_2.iloc[-1]:.2f} N", loc="left")
    ax.set_ylabel("O_F_ext_hat_K[2] / N")
    for ax in axes.flat:
        ax.axvline(grasp - origin, color="#64748b", linestyle=":", linewidth=1)
        ax.set_xlabel("相对首次观测到模型动作执行 / s")
        ax.grid(alpha=0.16)
    figure.text(
        0.07,
        0.035,
        "竖虚线：grasp 命令返回 success=true（不等于这时才首次持物）。约 100 Hz 抽样；关节误差不能换算为插孔偏差 mm。"
        "command_success_rate=1 也不表示物理动作到位。",
        fontsize=10,
    )
    save_figure(figure, output, "action_tracking")
    report = output / "timing_report.html"
    if report.exists():
        document = re.sub(r'<section id="action-tracking".*?</section>', "", report.read_text(), flags=re.DOTALL)
        svg = (output / "action_tracking.svg").read_text()
        svg = svg[svg.index("<svg") :]
        section = (
            '<section id="action-tracking" class="figure"><h2>模型动作是否执行到位</h2>'
            "<p>动作进入了控制循环，但实际关节没有严格跟到内部期望。动作段每时刻最大关节误差 "
            f"P95 为 <b>{result['active']['max_joint_error_deg']['p95']:.2f}°</b>。"
            "当前为笛卡尔阻抗控制，关节差异不能直接换算为末端插孔偏差；缺少期望 TCP 记录。</p>"
            '<p><a href="动作执行核验.md">完整核验说明</a> · <a href="action_tracking.png">下载 PNG</a>'
            ' · <a href="action_tracking.json">统计 JSON</a></p>' + svg + "</section>"
        )
        report.write_text(document.replace("</main>", section + "</main>", 1))
    active[
        [
            "capture_ts_unix",
            "action_seq",
            "row_before",
            *[f"{prefix}_{i}" for prefix in ("q", "q_d", "dq", "dq_d") for i in range(7)],
        ]
    ].to_csv(output / "joint_tracking.csv", index=False)
    print(output)


if __name__ == "__main__":
    main()
