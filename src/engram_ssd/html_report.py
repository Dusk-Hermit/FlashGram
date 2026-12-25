"""Offline HTML artifacts. No CDN, external requests or executable input data."""

import html
import json
from itertools import islice
from pathlib import Path


def json_preview(value):
    budget = [4096]

    def visit(node, depth=0):
        budget[0] -= 1
        if budget[0] < 0 or depth > 32:
            return "preview limit reached; use machine-readable result files"
        if isinstance(node, list):
            preview = [visit(item, depth + 1) for item in node[:32]]
            return (
                preview
                if len(node) <= 32
                else {
                    "total_items": len(node),
                    "preview": preview,
                    "omitted_items": len(node) - 32,
                }
            )
        if isinstance(node, dict):
            return {
                key: visit(item, depth + 1) for key, item in islice(node.items(), 128)
            }
        if isinstance(node, str) and len(node) > 4096:
            return node[:4096] + " [preview truncated]"
        return node

    return visit(value)


def render(document, title="Engram 实验报告"):
    escaped = html.escape(
        json.dumps(json_preview(document), ensure_ascii=False, indent=2)
    )
    checks = document.get("checks", [])
    is_plan = document.get("kind") == "experiment_plan_not_execution_results"
    rows = ""
    for check in checks:
        name = html.escape(str(check.get("name", "")))
        link = check.get("report") or check.get("log")
        if (
            link
            and not str(link).startswith("/")
            and ":" not in str(link)
            and ".." not in str(link).split("/")
        ):
            name = f'<a href="{html.escape(str(link), quote=True)}">{name}</a>'
        rows += (
            "<tr><td>"
            + name
            + "</td>"
            + "".join(
                f"<td>{html.escape(str(check.get(k, '')))}</td>"
                for k in ("status", "seconds", "detail")
            )
            + "</tr>"
        )
    metrics = ""
    if document.get("kind") == "paper_experiment_design_not_results":
        metrics += "<h2>八个主图组与三个宏观消融</h2><p>这是实验设计，不是执行结果。完整掩盖不是预设成功条件。</p><table><tr><th>图组</th><th>问题</th><th>对照</th><th>指标</th></tr>"
        for block in document["blocks"]:
            fields = [
                block["id"] + (" 消融" if block["ablation"] else ""),
                block["question"],
                "；".join(block["conditions"]),
                "；".join(block["metrics"]),
            ]
            metrics += (
                "<tr>"
                + "".join(f"<td>{html.escape(value)}</td>" for value in fields)
                + "</tr>"
            )
        metrics += "</table>"
    if is_plan:
        metrics += "<p><strong>这是实验计划，不是执行结果。</strong>环境通过只允许进入下一层，不代表论文假设已成立。</p>"
        for tier, label in document.get("tiers", {}).items():
            cases = [c for c in document.get("cases", []) if c["tier"] == tier]
            if not cases:
                continue
            metrics += f"<h2>{html.escape(label)}</h2><table><tr><th>实验与问题</th><th>对照条件</th><th>指标</th><th>依赖与当前入口</th></tr>"
            labels = {
                "local_runner_available": "本机组件入口可运行",
                "local_component_tests_available": "已接入本机组件测试",
                "hardware_pending": "待A100实盘验收",
                "component_graph_tested_full_model_pending": "组件Graph已测，整模待验收",
                "bounded_row_replay_available": "有界行回放可运行",
                "model_trace_join_pending": "待整模计时接入",
                "full_service_pending": "待真实服务验收",
                "optional_not_core_success_gate": "可选经济性，不是核心成功门槛",
                "matched_baseline_pending": "待公平路径基线",
                "bounded_cpu_counterfactual_available": "CPU同预载对照可运行",
                "cpu_counterfactual_and_gpu_exact_preload_available": "CPU反事实与GPU精确预载可运行",
                "dispatch_join_available_full_model_measurement_pending": "调度关联已接线，待整模测量",
                "local_oracles_and_capacity_kernel_bench_available": "局部参考与全驻留微基准可运行",
                "component_hooks_available": "组件接口已有，待整模对照",
                "resource_hooks_available": "资源接口已有，待整模对照",
                "CPU_layout_and_GPU_DS_oracles_available": "CPU布局与DS GPU参考已有",
                "row_trace_and_timeline_analysis_available": "行回放与时间线后处理已有",
                "pending": "尚待实验",
            }
            for case in cases:
                fields = [
                    case["id"] + "：" + case["question"],
                    "；".join(case["conditions"]),
                    "；".join(case["metrics"]),
                    "依赖："
                    + ", ".join(case["depends_on"])
                    + "；状态："
                    + labels.get(case["readiness"], case["readiness"]),
                ]
                metrics += (
                    "<tr>"
                    + "".join(f"<td>{html.escape(value)}</td>" for value in fields)
                    + "</tr>"
                )
            metrics += "</table>"
    for artifact in document.get("artifacts", []):
        link = artifact["report"]
        if not link.startswith("/") and ":" not in link and ".." not in link.split("/"):
            metrics += f'<p><a href="{html.escape(link, quote=True)}">{html.escape(artifact["name"])}</a></p>'
    benchmark = document.get("benchmark")
    if benchmark:
        metrics += "<h2>驻留 cache 基准，不含 I/O</h2><table><tr><th>策略</th><th>负载</th><th>引用</th><th>ways</th><th>query µs</th><th>commit µs</th></tr>"
        for value in benchmark.get("results", []):
            fields = [
                value["policy"],
                value["workload"],
                value["references"],
                value["ways"],
                value["query"]["median_us"],
                value["commit"]["median_us"],
            ]
            metrics += (
                "<tr>"
                + "".join(f"<td>{html.escape(str(v))}</td>" for v in fields)
                + "</tr>"
            )
        metrics += "</table>"
    for example in document.get("examples", []):
        times = example["timestamps_ns"]
        origin = times["prefetch"]
        span = max(1, max(times.values()) - origin)

        def x(t):
            return 150 + max(0, t - origin) / span * 800

        metrics += f"<h3>时间线示例 batch {example['batch']} · {html.escape(str(example['key']))}</h3>"
        metrics += (
            '<svg viewBox="0 0 1000 150" role="img" aria-label="同卡单批次 GPU 时间线">'
        )
        for lane, (label, start, end, color) in enumerate(
            (
                ("对应 Transformer", "block_start", "block_end", "#10b981"),
                ("Engram 取数", "prefetch", "ready", "#3b82f6"),
                ("cache 维护", "commit_start", "commit_end", "#f59e0b"),
            )
        ):
            y = 25 + lane * 35
            metrics += f'<text x="0" y="{y + 12}" font-size="14">{label}</text>'
            if start in times and end in times:
                metrics += f'<rect x="{x(times[start]):.2f}" y="{y}" width="{max(1, x(times[end]) - x(times[start])):.2f}" height="20" fill="{color}"/>'
        if "need" in times:
            position = x(times["need"])
            metrics += f'<path d="M{position:.2f} 10V125" stroke="#ef4444" stroke-width="2"/><text x="{min(position + 4, 860):.2f}" y="140" font-size="12">模型需要 Embedding</text>'
        metrics += f'<text x="150" y="14" font-size="12">0 → {span / 1000:.2f} µs；同 rank 相对时间</text></svg>'
    for group in document.get("groups", []):
        metrics += f"<h3>{html.escape(str(group['key']))}</h3><table><tr><th>指标与单位</th><th>n</th><th>p50</th><th>p95</th><th>p99</th><th>分布 p50</th></tr>"
        for name, value in group.get("metrics", {}).items():
            median = value["p50"]
            width = min(300, max(0, median) ** 0.5 * 8)
            metrics += (
                f"<tr><td>{html.escape(name)} ({'µs' if name.endswith('_us') else 'ms' if name.endswith('_ms') else 'ratio'})</td><td>{value['n']}</td>"
                f"<td>{median:.3f}</td><td>{value['p95']:.3f}</td><td>{value['p99']:.3f}</td>"
                f'<td><svg width="310" height="16"><rect width="{width:.2f}" height="14" fill="#3b82f6"/></svg></td></tr>'
            )
        metrics += "</table>"
    check_table = (
        ""
        if is_plan
        else f'<table id="checks"><thead><tr><th>项目</th><th>状态</th><th>秒</th><th>说明</th></tr></thead><tbody>{rows}</tbody></table>'
    )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>{html.escape(title)}</title><style>
body{{font:15px system-ui;max-width:1400px;margin:32px auto;padding:0 20px;color:#172033;background:#f8fafc}}
table{{border-collapse:collapse;width:100%;background:white;margin:16px 0}}td,th{{padding:9px;border:1px solid #ddd;text-align:left;overflow-wrap:anywhere}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}}input{{padding:10px;width:320px}}small{{color:#475569}}
</style><h1>{html.escape(title)}</h1>
<p>状态：{html.escape(str(document.get("status", "计划，未执行" if is_plan else "analysis")))} · 离线报告，无外部依赖。</p>
<p><small>时间单位以列名为准；分布条使用平方根缩放，仅辅助浏览。缺失测量不填零；模拟结果不是实盘结果。</small></p>
<input id="filter" placeholder="筛选项目或实验问题">{check_table}
{metrics}<details><summary>完整配置与原始结果</summary><pre>{escaped}</pre></details>
<script>document.getElementById('filter').oninput=function(){{for(const r of document.querySelectorAll('table tr'))if(r.querySelector('td'))r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase());}};</script></html>"""


def write_html(path: Path, document, title="Engram 实验报告"):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(render(document, title), encoding="utf-8")
    temporary.replace(path)
