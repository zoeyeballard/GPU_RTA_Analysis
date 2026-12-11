#!/usr/bin/env python3

import argparse
import html
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Node:
    name: str
    seconds: float
    children: list["Node"] = field(default_factory=list)


def parse_tree(report):
    rows = []
    root_column = None
    for line in report.splitlines():
        if "+-" not in line:
            continue
        match = re.match(r"^\s*([0-9]+(?:\.[0-9]*)?)\s+[0-9]+(?:\.[0-9]*)?", line)
        if match is None:
            continue
        branch_column = line.index("+-")
        name = line[branch_column + 2:].strip()
        if name == "<Total>":
            root_column = branch_column
            break
    if root_column is None:
        raise ValueError("gprofng report did not contain a call-tree root")

    for line in report.splitlines():
        if "+-" not in line:
            continue
        match = re.match(r"^\s*([0-9]+(?:\.[0-9]*)?)\s+[0-9]+(?:\.[0-9]*)?", line)
        if match is None:
            continue
        branch_column = line.index("+-")
        name = line[branch_column + 2:].strip()
        depth_numerator = (
            branch_column - root_column - line[:branch_column].count("|")
        )
        if depth_numerator < 0 or depth_numerator % 2:
            continue
        depth = depth_numerator // 2
        rows.append((depth, float(match.group(1)), name))

    stack = []
    root = None
    for depth, seconds, name in rows:
        while len(stack) > depth:
            stack.pop()
        node = Node(name=name, seconds=seconds)
        if depth == 0:
            if root is not None:
                raise ValueError("gprofng report contains multiple call-tree roots")
            root = node
            stack = [node]
        else:
            if len(stack) != depth:
                raise ValueError("could not decode gprofng call-tree indentation")
            stack[-1].children.append(node)
            stack.append(node)
    if root is None or root.seconds <= 0.0:
        raise ValueError("gprofng call tree has no positive CPU sample time")
    return root


def maximum_depth(node, depth=0):
    return max(
        [depth]
        + [maximum_depth(child, depth + 1) for child in node.children]
    )


def color_for(name, depth):
    hue = (sum((index + 1) * ord(char) for index, char in enumerate(name))
           + depth * 47) % 360
    return f"hsl({hue}, 62%, 72%)"


def render_svg(root, title, report, output):
    width = 1500
    row_height = 24
    depth = maximum_depth(root)
    height = max(360, (depth + 1) * row_height + 145)
    margin = 30
    plot_width = width - 2 * margin
    base_y = height - 105 - row_height
    warnings = "profile data may be unreliable" in report
    duration_match = re.search(
        r"Data Collection Duration:\s*([0-9.]+)", report
    )
    duration = (
        f"Collection duration: {duration_match.group(1)} s"
        if duration_match
        else "Collection duration unavailable"
    )
    elements = []
    clip_number = 0

    def draw(node, x, node_depth, node_width):
        nonlocal clip_number
        y = base_y - node_depth * row_height
        clip_id = f"clip{clip_number}"
        clip_number += 1
        elements.append(
            f'<clipPath id="{clip_id}"><rect x="{x:.2f}" y="{y}" '
            f'width="{max(0.0, node_width):.2f}" height="19"/></clipPath>'
        )
        elements.append(
            f'<g><title>{html.escape(node.name)}: '
            f'{node.seconds:.3f} sampled CPU seconds</title>'
            f'<rect x="{x:.2f}" y="{y}" width="{node_width:.2f}" '
            f'height="19" fill="{color_for(node.name, node_depth)}" '
            f'stroke="#ffffff" stroke-width="1"/>'
            f'<text x="{x + 4:.2f}" y="{y + 14}" font-size="11" '
            f'clip-path="url(#{clip_id})">{html.escape(node.name)}</text></g>'
        )
        children = sorted(node.children, key=lambda child: child.seconds,
                          reverse=True)
        children_total = sum(child.seconds for child in children)
        scale = min(1.0, node.seconds / children_total) if children_total else 1.0
        child_x = x
        for child in children:
            child_width = node_width * child.seconds * scale / node.seconds
            draw(child, child_x, node_depth + 1, child_width)
            child_x += child_width

    draw(root, margin, 0, plot_width)
    note = (
        "Collector warned that the interval timer changed and samples may be "
        "unreliable."
        if warnings
        else "gprofng clock-sampled CPU call-tree attribution."
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        "<style>text{font-family:DejaVu Sans,Arial,sans-serif;fill:#17202a}"
        " .subtitle{font-size:13px}</style>",
        f'<text x="{margin}" y="28" font-size="20" font-weight="bold">'
        f'{html.escape(title)} CPU call-tree flame graph</text>',
        f'<text class="subtitle" x="{margin}" y="52">{duration}; '
        f'{root.seconds:.3f} sampled CPU seconds</text>',
        *elements,
        f'<text class="subtitle" x="{margin}" y="{height - 45}">'
        f'{html.escape(note)} This is reconstructed from gprofng aggregate '
        f'call-tree metrics, not raw PC-stack samples; GPU execution is not '
        f'represented.</text>',
        "</svg>",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(svg), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Render a flame-graph-style SVG from a gprofng call tree."
    )
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--report-output", type=Path)
    args = parser.parse_args()

    result = subprocess.run(
        [
            "gprofng",
            "display",
            "text",
            "-header",
            "-calltree",
            str(args.experiment),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report_path = args.report_output or args.output.with_suffix(".calltree.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(result.stdout, encoding="utf-8")
    tree = parse_tree(result.stdout)
    render_svg(tree, args.title, result.stdout, args.output)
    print(f"Wrote {args.output} and {report_path}")


if __name__ == "__main__":
    main()
