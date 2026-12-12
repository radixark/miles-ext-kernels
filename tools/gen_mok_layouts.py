"""Generate the layout-bound MoK kernels (scheduler count/rows per (EP size, local experts), output epilogues per top-k)
from the shipped ones, and check the generator against every shipped layout and top-k before writing new ones.

    python tools/gen_mok_layouts.py --layout 16 24 --topk 6
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "miles_ext_kernels/cake/_vendor/cake_mok_bf16"
CSRC = PACKAGE / "csrc"
ARCHES = ("sm_100a", "sm_103a", "sm_107a")


def count_kernel(ep: int, local: int) -> str:
    """The count kernel of (ep, local) from the shipped (32, 8) one: every EP- or expert-sized constant rewritten."""
    text = (CSRC / "cake_mok_count_32_8.cu").read_text()
    experts = ep * local
    swaps = [
        ("#define SMEM_HISTOGRAM_STAGE_BYTES 1024", f"#define SMEM_HISTOGRAM_STAGE_BYTES {experts * 4}"),
        ("#define SMEM_HISTOGRAM_STRIDE 1024", f"#define SMEM_HISTOGRAM_STRIDE {experts * 4}"),
        ("#define SMEM_OWNER_BINS_STAGE_BYTES 128", f"#define SMEM_OWNER_BINS_STAGE_BYTES {ep * 4}"),
        ("#define SMEM_OWNER_BINS_STRIDE 128", f"#define SMEM_OWNER_BINS_STRIDE {ep * 4}"),
        ("#define SMEM_TOTAL 1024", f"#define SMEM_TOTAL {max(experts * 4, 128)}"),
        ("kernel_cake_mok_count_32_8(", f"kernel_cake_mok_count_{ep}_{local}("),
        ("smem_static_raw[128]", f"smem_static_raw[{ep * 4}]"),
        ("int route_count = 32 * rank_stride;", f"int route_count = {ep} * rank_stride;"),
        ("int first_expert = rank * 8;", f"int first_expert = rank * {local};"),
        ("int last_expert = first_expert + 8;", f"int last_expert = first_expert + {local};"),
        ("for (int i = tid; i < 256; i += 1024)", f"for (int i = tid; i < {experts}; i += 1024)"),
        ("for (int i_1 = tid; i_1 < 32; i_1 += 1024)", f"for (int i_1 = tid; i_1 < {ep}; i_1 += 1024)"),
        ("(expert - first_expert) * 32 + peer", f"(expert - first_expert) * {ep} + peer"),
        ("expert < 256)", f"expert < {experts})"),
        ("owner_bins[expert / 8]", f"owner_bins[expert / {local}]"),
        ("for (int i_2 = tid; i_2 < 256; i_2 += 1024)", f"for (int i_2 = tid; i_2 < {experts}; i_2 += 1024)"),
        ("for (int i_3 = tid; i_3 < 32; i_3 += 1024)", f"for (int i_3 = tid; i_3 < {ep}; i_3 += 1024)"),
        ("counts[256 + i_3]", f"counts[{experts} + i_3]"),
    ]
    return _swap(text, swaps)


def rows_kernel(ep: int, local: int) -> str:
    text = (CSRC / "cake_mok_rows_32_8.cu").read_text()
    swaps = [
        ("#define SMEM_PEER_COUNTS_STAGE_BYTES 128", f"#define SMEM_PEER_COUNTS_STAGE_BYTES {ep * 4}"),
        ("#define SMEM_PEER_COUNTS_STRIDE 128", f"#define SMEM_PEER_COUNTS_STRIDE {ep * 4}"),
        ("#define SMEM_TOTAL 128", f"#define SMEM_TOTAL {max(ep * 4, 128)}"),
        ("kernel_cake_mok_rows_32_8(", f"kernel_cake_mok_rows_{ep}_{local}("),
        ("int first_expert = rank * 8;", f"int first_expert = rank * {local};"),
        ("for (int idx = bid; idx < 256; idx += num_bids)", f"for (int idx = bid; idx < {ep * local}; idx += num_bids)"),
        ("int local_expert = idx / 32;", f"int local_expert = idx / {ep};"),
        ("int peer = idx % 32;", f"int peer = idx % {ep};"),
        ("for (int p = tid; p < 32; p += 1024)", f"for (int p = tid; p < {ep}; p += 1024)"),
        ("counts[local_expert * 32 + p]", f"counts[local_expert * {ep} + p]"),
        ("for (int p_1 = 0; p_1 < 32; p_1++)", f"for (int p_1 = 0; p_1 < {ep}; p_1++)"),
    ]
    return _swap(text, swaps)


def _swap(text: str, swaps: list[tuple[str, str]]) -> str:
    for old, new in swaps:
        if text.count(old) != 1:
            raise SystemExit(f"template line {old!r} occurs {text.count(old)} times")
        text = text.replace(old, new)
    return text


def epilogue_kernel(direction: str, topk: int) -> str:
    """The output (forward: shared + sum_k score_k * routed_k) or input-gradient (backward: shared + sum_k routed_k)
    epilogue for topk routed rows per token, from the shipped top-8 one."""
    text = (CSRC / f"cake_mok_epilogue_{direction}_8.cu").read_text()
    head, rest = text.split(f"kernel_cake_mok_epilogue_{direction}_8(", 1)
    head = head + f"kernel_cake_mok_epilogue_{direction}_{topk}("
    start = rest.index("                unsigned int values[36];")
    stop = rest.index("                unsigned int packed[4];")
    body = rest[:start]
    if direction == "forward":
        loads = re.search(r"( +)float weight\[8\];\n(?:.*\n){8}", body)
        indent = loads.group(1)
        weights = f"{indent}float weight[{topk}];\n" + "".join(
            f"{indent}weight[{s}] = scores[token * {topk}{'' if s == 0 else f' + {s}'}];\n" for s in range(topk)
        )
        body = body[: loads.start()] + weights + body[loads.end():]
    rows = rest[start:stop]
    out = [f"                unsigned int values[{4 * (topk + 1)}];\n"]
    blocks = re.findall(r"( {16}\{\n(?:.*\n)*? {16}\}\n)", rows)
    out.append(blocks[0])
    template = blocks[1]
    for s in range(topk):
        block = template.replace("_uv4_1_", f"_uv4_{s + 1}_").replace("values[4 + ", f"values[{4 * (s + 1)} + ")
        block = block.replace("row * 8ull + 0ull *", f"row * {topk}ull + {s}ull *")
        out.append(block)
    tail = rows[rows.index("                float acc[8];"):]
    acc_init = tail[: tail.index("                float2 term_0")]
    out.append(acc_init)
    terms = tail[tail.index("                float2 term_0"):]
    one_slot = re.match(r"((?: {16}float2 term_\d+ = .*\n(?: {16}acc\[\d\] = .*\n){2}){4})", terms).group(1)
    for s in range(topk):
        block = one_slot
        for w in range(4):
            block = block.replace(f"term_{w} ", f"term_@{4 * s + w} ").replace(f"term_{w}.", f"term_@{4 * s + w}.")
            block = block.replace(f"values[{4 + w}]", f"values[@{4 * (s + 1) + w}]")
        block = block.replace("weight[0]", f"weight[{s}]").replace("@", "")
        out.append(block)
    return head + body + "".join(out) + rest[stop:]


def check_against_shipped() -> None:
    for name in sorted(p.name for p in CSRC.glob("cake_mok_count_*_*.cu")):
        ep, local = (int(v) for v in re.match(r"cake_mok_count_(\d+)_(\d+)\.cu", name).groups())
        if ep == 1:
            continue  # the shipped EP-1 kernels fold the size-1 products away
        for make, kind in ((count_kernel, "count"), (rows_kernel, "rows")):
            shipped = (CSRC / f"cake_mok_{kind}_{ep}_{local}.cu").read_text()
            if make(ep, local) != shipped:
                raise SystemExit(f"generator does not reproduce cake_mok_{kind}_{ep}_{local}.cu")
    for direction in ("forward", "backward"):
        for topk in (2, 8):
            if epilogue_kernel(direction, topk) != (CSRC / f"cake_mok_epilogue_{direction}_{topk}.cu").read_text():
                raise SystemExit(f"generator does not reproduce cake_mok_epilogue_{direction}_{topk}.cu")
    print("generator reproduces every shipped count/rows layout and both shipped epilogue top-k")


def register(sources: dict, build: dict, role: str, library: str, files: list[str], flags: list[str], arguments: list[str]) -> None:
    sources[role] = {"library": library, "arches": list(ARCHES), "arguments": arguments}
    libs = [lib for lib in build["libraries"] if not lib["name"].startswith(library + "_sm_")]
    template = next(lib for lib in build["libraries"] if lib["name"].startswith("cake_mok_pad_16_sm_"))
    digests = {f: hashlib.sha256((PACKAGE / f).read_bytes()).hexdigest() for f in files}
    for arch in ARCHES:
        reference = next(lib for lib in build["libraries"] if lib["name"] == f"cake_mok_pad_16_{arch}")
        closure = hashlib.sha256("".join(digests[f] for f in sorted(files)).encode() + arch.encode()).hexdigest()
        libs.append(
            {**reference, "name": f"{library}_{arch}", "path": f"aot/{library}_{arch}.so", "nvcc_flags": flags,
             "sources": files, "sha256": digests, "closure_sha256": closure}
        )
    build["libraries"] = libs
    del template


def _list_in_python(layouts: list[list[int]], topks: list[int]) -> None:
    """The Python side only loads layouts and top-k it lists: add the generated ones to SCHEDULER_LAYOUTS and
    EPILOGUE_TOPKS."""
    path = PACKAGE / "_kernels.py"
    text = path.read_text()
    block = re.search(r"SCHEDULER_LAYOUTS = \((.*?)\n\)", text, re.S)
    listed = {tuple(int(v) for v in m) for m in re.findall(r"\((\d+), (\d+)\)", block.group(1))}
    added = "".join(f"\n    ({ep}, {local})," for ep, local in layouts if (ep, local) not in listed)
    text = text[: block.end(1)] + added + text[block.end(1) :]
    topk_line = re.search(r"EPILOGUE_TOPKS = \(([^)]*)\)", text)
    known = sorted({int(v) for v in topk_line.group(1).replace(" ", "").split(",") if v} | set(topks))
    text = text[: topk_line.start()] + f"EPILOGUE_TOPKS = ({', '.join(map(str, known))})" + text[topk_line.end() :]
    path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", nargs=2, type=int, action="append", default=[], metavar=("EP", "LOCAL"))
    parser.add_argument("--topk", type=int, action="append", default=[])
    args = parser.parse_args()
    check_against_shipped()
    sources = json.loads((PACKAGE / "sources.json").read_text())
    build = json.loads((PACKAGE / "build.json").read_text())
    shipped_sources, shipped_build = dict(sources), json.loads(json.dumps(build))
    for ep, local in args.layout:
        if not (CSRC / f"cake_mok_pad_{ep}.cu").exists():
            raise SystemExit(f"no pad kernel for EP {ep}")
        for kind, make in (("count", count_kernel), ("rows", rows_kernel)):
            name = f"cake_mok_{kind}_{ep}_{local}"
            (CSRC / f"{name}.cu").write_text(make(ep, local))
            ref = shipped_sources[f"{kind}_32_8"]
            smem = max(ep * local * 4, 128) if kind == "count" else max(ep * 4, 128)
            ref_flags = next(l for l in shipped_build["libraries"] if l["name"] == f"cake_mok_{kind}_32_8_sm_100a")["nvcc_flags"]
            flags = [f"-DCAKE_MOK_KERNEL=kernel_{name}"] + [
                f"-DCAKE_MOK_DYN_SMEM={smem}u" for f in ref_flags if f.startswith("-DCAKE_MOK_DYN_SMEM")
            ]
            register(sources, build, f"{kind}_{ep}_{local}", name, [f"csrc/{name}.cu", f"csrc/cake_mok_{kind}_binding.cu"], flags, ref["arguments"])
    for topk in args.topk:
        binding = CSRC / f"cake_mok_epilogue_{topk}_binding.cu"
        shipped_binding = (CSRC / "cake_mok_epilogue_8_binding.cu").read_text()
        binding.write_text(shipped_binding.replace("epilogue_forward_8", f"epilogue_forward_{topk}").replace("epilogue_backward_8", f"epilogue_backward_{topk}"))
        for direction in ("forward", "backward"):
            name = f"cake_mok_epilogue_{direction}_{topk}"
            (CSRC / f"{name}.cu").write_text(epilogue_kernel(direction, topk))
            ref = shipped_sources[f"epilogue_{direction}_8"]
            ref_flags = next(l for l in shipped_build["libraries"] if l["name"] == f"cake_mok_epilogue_{direction}_8_sm_100a")["nvcc_flags"]
            flags = [f.replace(f"epilogue_{direction}_8", f"epilogue_{direction}_{topk}") for f in ref_flags]
            register(sources, build, f"epilogue_{direction}_{topk}", name, [f"csrc/{name}.cu", f"csrc/cake_mok_epilogue_{topk}_binding.cu"], flags, ref["arguments"])
    _list_in_python(args.layout, args.topk)
    (PACKAGE / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    (PACKAGE / "build.json").write_text(json.dumps(build, indent=2) + "\n")
    print("wrote", [f"count/rows_{e}_{l}" for e, l in args.layout], [f"epilogue_*_{k}" for k in args.topk])


if __name__ == "__main__":
    main()
