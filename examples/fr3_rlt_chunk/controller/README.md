# C10 执行反馈契约

此控制器只接受 `fr3_base40k_chunk_rlt_v2` envelope 中的 `10×8` 绝对法兰位姿块，行频率为 15 Hz。旧 Base、H15、H50 和旧 RLT 协议不属于此入口。

接收和采纳时都检查原始 `capture_ts` 的新鲜度，最大 0.5 秒。采纳只把轨迹起点改为当前采纳时刻，保留真实观测时间和连续 OTG 的位置、速度、加速度状态。十行均进入曲线，首行索引为 0。未消耗完的策略块不能被新策略块覆盖。

状态消息的字段位置：

| 路径 | 含义 |
| --- | --- |
| `execution_status.action_id` | 当前采纳的动作块 ID |
| `execution_status.first_row` | 实际采纳的首行索引，C10 客户端要求显式为 0 |
| `execution_status.total_rows` | 本块总行数，固定 10 |
| `execution_status.completed_rows` | 采纳时间轴上已消耗的周期数 |
| `execution_status.rlt_control.chunk_clock` | 固定 `adoption` |
| `execution_status.rlt_control.adoption_ts_unix` | 实际采纳时刻 |
| `execution_status.rlt_control.chunk_completion` | `running`、`horizon_consumed` 或 `interrupted`；未运行时为 `idle` |
| `execution_status.rlt_control.completion_ts_unix` | 消耗完成或中断时刻 |

行 i 的位置目标位于采纳后的 `(i+1)/15` 秒。默认 OTG lookahead 为 0.08 秒，实际追踪未来曲线。`horizon_consumed` 表示十个周期、共约 0.667 秒已经过去，随后进入受约束制动；它不表示实际机械臂已到达全部十个目标。

夹爪保留原有行为：行 i 在采纳后的 `i/15` 秒派发，不等待位置目标到达，较该行位置 knot 早一个周期；硬件调用异步执行。策略首次闭爪后的开爪锁继续生效，人工明确开爪与复位仍按既有路径处理。

Python `ChunkCycle.observe()` 接收上述 `execution_status`。合法首次反馈产生 `chunk_ack`；完整消耗产生 `chunk_complete` 并更新 `completed_at`；中断产生 `chunk_interrupted`、清除 pending，不更新 `completed_at`，也不伪造完整消耗。调用者收到中断后需转入 HOLD，并按实际前缀保存部分记录。若首次反馈已经是中断或完整消耗，则同次先返回 ack，再返回对应事件。
