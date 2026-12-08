"""Tests of the ch09 benchmark harness (no GPU, no timings).

The harness is what turns ch09's racy kernels into published numbers,
so its checks, its gate and its summaries are tested here on tiny
scenes. Nothing here measures anything: every timing these tests take
is thrown away.

Run:

    nice -n 10 uv run pytest src/flood_fill_cuda/chapters/ch09_cpu_nthreads/benchmarks/
"""

import numpy as np
import pytest

from ...ch03_gpu_1blob_nblock import scenes
from ...ch05_gpu_nblob_nblock import scenes as scenes5
from . import benchmark as B


def _args(*argv):
    """Harness settings for a test: no gate, small rounds."""
    args = B.parse_args(["--no-gate", "--no-gpu", *argv])
    args.threads = [1, 2]
    return args


def _scene(kind):
    if kind == "one":
        img, sx, sy = scenes.square_scene(96, 80, 60, 50)
        return img, (sx, sy), (8,)
    img, _ = scenes5.random_blobs_scene(150, 110, 0.3, 1)
    return img, None, (8,)


def _cells(kind, args):
    img, seed, conns = _scene(kind)
    ref = B.reference(kind, img, seed, conns)
    work = np.empty_like(img)
    one = B.OneCore(img.shape[0], img.shape[1], kind)
    return B.cpu_cells("t", kind, img, seed, conns, ref, args, work, one), work


@pytest.mark.parametrize("kind,key", [
    ("one", "ch09_pixel_t2_c8"), ("one", "ch09_tile_t2_c8"),
    ("one", "ch09_tile_fill_t1_c8"), ("one", "one_fill_c8"),
    ("many", "ch09_labels_t2"), ("many", "one_label")])
def test_every_timed_output_is_checked(kind, key):
    """One timed call in the middle of round 0 writes a wrong pixel:
    the cell must fail its checks, and no other cell may."""
    args = _args("--cpu-rounds", "2", "--max-calls", "3", "--round-s", "5")
    cells, work = _cells(kind, args)
    cell = next(c for c in cells if c["key"] == key)
    calls = {"n": 0}
    real = cell["fn"]

    def corrupt_fourth_call():
        # call 1 untimed, call 2 the first timed one, calls 3-5 round 0
        real()
        calls["n"] += 1
        if calls["n"] == 4:
            work[0, 0] = (1, 2, 3)
    cell["fn"] = corrupt_fourth_call
    B.cpu_pass(cells, args)
    rec = {c["key"]: B.cpu_record(c) for c in cells}
    assert cell["calls"] == 3 and calls["n"] == 8
    assert rec[key]["checks_ok"] is False
    assert rec[key]["call_mismatches"] == 1
    assert all(r["checks_ok"] for k, r in rec.items() if k != key)
    assert all(r["calls_checked"] == 7 for r in rec.values())


def test_unavailable_thread_counts_stop_the_run():
    """A process that starts with a narrower CPU affinity sees fewer
    threads (NUMBA_NUM_THREADS is fixed at start-up): the run must stop
    before warming up, not drop the 16-thread cells and go on."""
    with pytest.raises(SystemExit, match="16"):
        B.select_threads([1, 2, 4, 8, 16], limit=8)
    with pytest.raises(SystemExit):
        B.select_threads([0, 1], limit=16)
    assert B.select_threads([16, 1, 2, 2], limit=16) == [1, 2, 16]


def _leaves(d):
    if isinstance(d, dict):
        for v in d.values():
            yield from _leaves(v)
    elif isinstance(d, (list, tuple)):
        for v in d:
            yield from _leaves(v)
    else:
        yield d


def test_runtime_is_recorded_without_paths():
    """The session records how the CPU side was scheduled: the layer,
    the chunk size, niceness, affinity, the OpenMP variables, the
    kernel and the OpenMP runtime, and the CPU topology the guest sees.
    No value may hold a path (results are committed)."""
    info = B.runtime_info()
    for k in ("threading_layer", "parallel_chunksize", "niceness",
              "affinity_cpus", "numba_num_threads", "kernel", "wsl",
              "openmp_env", "runtime_libs"):
        assert k in info, k
    for k in ("OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "OMP_PROC_BIND",
              "OMP_PLACES"):
        assert k in info["openmp_env"], k
    host = B._host_info()
    for k in ("hypervisor", "cores_seen", "threads_per_core_seen",
              "cpufreq_visible"):
        assert k in host, k
    assert not any("/" in str(v) for v in _leaves(info))
    assert not any("/" in str(v) for v in _leaves(host))


def test_timed_run_refuses_a_skewed_runtime():
    """nice, a narrowed affinity or a preset OpenMP wait policy would
    bias the 16-thread cells against the one-core ones: a timed run
    stops unless a flag allows it; a smoke run only notes it."""
    base = {"niceness": 0, "affinity_cpus": 16, "numba_num_threads": 16,
            "openmp_env": {"OMP_WAIT_POLICY": "unset"}}
    args = B.parse_args([])
    assert B.check_runtime(args, base) == []
    with pytest.raises(SystemExit, match="nice"):
        B.check_runtime(args, {**base, "niceness": 10})
    with pytest.raises(SystemExit, match="affinity"):
        B.check_runtime(args, {**base, "affinity_cpus": 8})
    with pytest.raises(SystemExit, match="OMP_WAIT_POLICY"):
        B.check_runtime(args, {**base,
                               "openmp_env": {"OMP_WAIT_POLICY": "PASSIVE"}})
    allowed = B.parse_args(["--allow-nice", "--allow-openmp-env"])
    notes = B.check_runtime(allowed, {
        **base, "niceness": 10,
        "openmp_env": {"OMP_WAIT_POLICY": "PASSIVE"}})
    assert len(notes) == 2
    smoke = B.parse_args(["--smoke"])
    assert len(B.check_runtime(smoke, {**base, "niceness": 10})) == 1


def test_settle_waits_until_the_pool_is_parked():
    """After a 16-thread call libgomp's idle workers spin before they
    sleep: settle_workers() returns once they stopped using CPU."""
    if B._pool_cpu_ns() is None:
        pytest.skip("no per-thread schedstat on this kernel")
    img, sx, sy = scenes.square_scene(256, 256, 128, 128)
    from .. import flood_fill as ff
    eng = ff.TileBFS(256, 256, threads=16)
    for _ in range(3):
        eng.run(img.copy(), sx, sy)
        got = B.settle_workers()
        assert got["settled"] is True, got
        a = B._pool_cpu_ns()
        B.time.sleep(0.02)
        # parked: well under one CPU's worth over 20 ms
        assert B._pool_cpu_ns() - a < 5_000_000


def test_every_cell_batch_starts_on_a_parked_pool(monkeypatch):
    """A one-core cell must not start next to the workers of the
    16-thread cell before it: cpu_pass settles before every batch."""
    args = _args("--cpu-rounds", "2", "--max-calls", "2", "--round-s", "5")
    cells, _ = _cells("one", args)
    seen = []
    monkeypatch.setattr(B, "settle_workers",
                        lambda **kw: seen.append(1) or {"settled": True})
    B.cpu_pass(cells, args)
    # the first timed call, and every batch of every round
    assert len(seen) >= len(cells) * (1 + args.cpu_rounds)


class _FakeProc:
    """/proc/stat and this process's CPU time, advanced one second per
    read pair: `others` and `own` CPUs busy out of 16."""

    def __init__(self, others, own):
        self.others, self.own = others, own
        self.busy = self.total = 0
        self.own_s = 0.0
        self.n = 0

    def cpu_busy(self):
        self.n += 1
        if self.n % 2 == 0:              # the second read of a window
            self.busy += int(100 * (self.others + self.own))
            self.total += 1600
            self.own_s += self.own
        return self.busy, self.total

    def own_cpu_s(self):
        return self.own_s


@pytest.mark.parametrize("others,own,threshold,quiet", [
    (0.2, 0.0, 3.0, True),
    (1.5, 0.0, 3.0, False),       # 9.4%: passed the old 10% gate
    (1.5, 0.0, 10.0, True),
    (0.2, 12.0, 3.0, True),       # this process's own threads don't count
])
def test_gate_counts_only_the_rest_of_the_machine(monkeypatch, others, own,
                                                  threshold, quiet):
    fake = _FakeProc(others, own)
    monkeypatch.setattr(B, "_cpu_busy", fake.cpu_busy)
    monkeypatch.setattr(B, "_own_cpu_s", fake.own_cpu_s)
    monkeypatch.setattr(B.time, "sleep", lambda s: None)
    got = B.wait_quiet(0, True, threshold)
    assert got["quiet"] is quiet
    assert got["others_pct"] == pytest.approx(100 * others / 16, abs=0.1)


def test_cpu_rounds_hold_8_threads_to_the_strict_gate():
    assert B.gate_threshold(16) == B.QUIET_BUSY_PCT_PARALLEL <= 3.0
    assert B.gate_threshold(1) == B.QUIET_BUSY_PCT


def test_a_loaded_round_is_run_again(monkeypatch):
    """A round whose others' share went over the threshold is discarded
    and run again (up to MAX_ROUND_REDOS times), so its samples never
    reach the medians; the discarded attempts are recorded."""
    args = _args("--cpu-rounds", "2", "--max-calls", "2", "--round-s", "5")
    args.gate = True
    cells, _ = _cells("one", args)
    script = [20.0, 0.0, 0.0]           # round 0 loaded once, then quiet

    class Meter:
        def __init__(self, kind="batch"):
            self.kind = kind

        def read(self):
            pct = script.pop(0) if self.kind == "round" else 0.0
            return {"others_pct": pct, "machine_pct": pct}
    monkeypatch.setattr(B, "LoadMeter", Meter)
    monkeypatch.setattr(B, "wait_quiet", lambda *a, **k: {"quiet": True})
    rounds = B.cpu_pass(cells, args)
    assert [len(r["discarded_attempts"]) for r in rounds] == [1, 0]
    assert not any(r["loaded"] for r in rounds)
    for c in cells:
        assert len(c["times"]) == 2 * c["calls"]
        assert len(c["round_medians"]) == 2
    # every round starts with the probe, relative to the session's first
    assert all(r["probe"]["serial_ms"] > 0 for r in rounds)
    assert "parallel_rel" in rounds[-1]["probe"]


def test_gpu_part_stops_its_sampler(monkeypatch):
    """nvidia-smi samples about 7 times a second and wakes a reader
    thread each time: it must be stopped when the GPU blocks end, not
    run through the CPU passes, where each sample preempts a worker of
    a 16-thread cell."""
    events = []

    class FakeGpu:
        device, sm_count, cc = "fake", 1, (8, 9)

    class FakeSampler:
        def stop(self):
            events.append("stop")
    monkeypatch.setattr(B, "Gpu", FakeGpu)
    monkeypatch.setattr(B, "Sampler", FakeSampler)
    monkeypatch.setattr(B, "gpu_scene", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(B, "reference", lambda *a, **k: {})
    monkeypatch.setattr(B, "_smi", lambda q: None)
    monkeypatch.setattr(B.time, "sleep", lambda s: events.append("cooldown"))
    args = _args("--cooldown", "1")
    args.no_gpu = False
    img, seed, conns = _scene("one")
    B.run_gpu_blocks([{"scene": "t", "gpu": {}}],
                     [("t", "one", img, seed, conns)], [], args)
    assert events == ["stop", "cooldown"]


def test_session_names_the_gpu(monkeypatch):
    """The GPU numbers must say which GPU and driver made them: the
    device, its SMs, the driver, the max clocks, and the clocks at the
    start and the end of the GPU blocks."""
    answers = {
        "driver_version,clocks.max.sm,clocks.max.mem": ["610.62", "3105",
                                                        "8001"],
        "clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw": [
            "210", "405", "P8", "41", "3.2"]}
    monkeypatch.setattr(B, "_smi", lambda q: answers[q])

    class FakeGpu:
        device, sm_count, cc = "Some GPU", 24, (8, 9)
    info = B.gpu_identity(FakeGpu())
    assert info == {"device": "Some GPU", "sm_count": 24,
                    "compute_capability": "8.9", "driver": "610.62",
                    "max_sm_mhz": 3105, "max_mem_mhz": 8001}
    clk = B.gpu_clocks()
    assert clk == {"sm_mhz": 210, "mem_mhz": 405, "pstate": "P8",
                   "temperature_c": 41, "power_w": 3.2}
    monkeypatch.setattr(B, "_smi", lambda q: None)
    assert B.gpu_clocks() == {}


def _cell(ms, rounds=2, **meta):
    return {"ms": ms, "round_medians": [ms] * rounds, **meta}


def test_each_variant_is_paired_with_its_own_gpu_chapter():
    """Same work, same idea: the pixel BFS against ch03's pixel BFS at
    the same connectivity, the tile BFS against ch07, the labels against
    ch08's first version. Every factor names its GPU cell, and the
    factors against the other GPU cells are kept apart."""
    row = {"connectivities": [8, 4], "cells": {
        "ch09_pixel_t1_c8": _cell(400.0), "ch09_pixel_t16_c8": _cell(200.0),
        "ch09_tile_t1_c8": _cell(100.0), "ch09_tile_t16_c8": _cell(31.0),
        "one_fill_paint_c8": _cell(1400.0), "one_fill_c8": _cell(1390.0)},
        "gpu": {"ch07_c8": {"ms": 3.1, "connectivity": 8},
                "ch03_conn8": {"ms": 96.9, "connectivity": 8},
                "ch03_wc_bare": {"ms": 70.9, "connectivity": 8},
                "ch07_c4": {"ms": 3.3, "connectivity": 4},
                "ch03_conn4": {"ms": 133.3, "connectivity": 4}}}
    sm = B.summarize(row, "one", [1, 16])
    px, tl = sm["pixel_c8"][16], sm["tile_c8"][16]
    assert px["gpu_cell"] == "ch03_conn8"
    assert px["gpu_x"] == pytest.approx(200.0 / 96.9)
    assert px["gpu_x_other"] == {"ch07_c8": pytest.approx(200.0 / 3.1),
                                 "ch03_wc_bare": pytest.approx(200 / 70.9)}
    assert tl["gpu_cell"] == "ch07_c8"
    assert tl["gpu_x"] == pytest.approx(31.0 / 3.1)
    many = {"connectivities": [8], "cells": {
        "ch09_labels_t16": _cell(20.0), "one_label_paint": _cell(300.0)},
        "gpu": {"ch08_old": {"ms": 2.2, "connectivity": 8},
                "ch08": {"ms": 1.9, "connectivity": 8}}}
    lb = B.summarize(many, "many", [16])["labels"][16]
    assert lb["gpu_cell"] == "ch08_old"
    assert lb["gpu_x_other"] == {"ch08": pytest.approx(20.0 / 1.9)}


def test_probe_chain_is_real_work():
    """The calibration probe must cost the time of its steps, or its
    ratios mean nothing: a multiply-add chain was reassociated (0.1 ns a
    step) and, in the prange, ran 1M steps in 0.014 ms. A xorshift step
    is six dependent operations: at least about 1 ns on any current
    core, so 0.5 ns is a safe floor."""
    import time
    from .. import flood_fill as ff

    def best(fn, *a):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            fn(*a)
            ts.append(time.perf_counter() - t0)
        return min(ts)
    n = 2_000_000
    B._probe_chain(10, 1)
    assert best(B._probe_chain, n, 1) > 0.5e-9 * n
    with ff.num_threads(2):
        B._probe_all(10, 2)
        assert best(B._probe_all, n, 2) > 0.5e-9 * n


def test_dispatch_cells_measure_the_fixed_cost_on_the_cpu_only(monkeypatch):
    """The CPU clock carries Python, the checks and every njit dispatch,
    which the GPU's events hide: 1 x 1 scenes measure that fixed cost
    at every thread count. They have no GPU cells."""
    args = _args("--scenes", "dispatch")
    got = {n: (k, im.shape) for n, k, im, sd, c in B.build_scenes(args)}
    assert got == {"dispatch_1x1": ("one", (1, 1, 3)),
                   "dispatch_1x1_labels": ("many", (1, 1, 3))}
    seen = []

    class FakeGpu:
        device, sm_count, cc = "fake", 1, (8, 9)

    class FakeSampler:
        def stop(self):
            pass
    monkeypatch.setattr(B, "Gpu", FakeGpu)
    monkeypatch.setattr(B, "Sampler", FakeSampler)
    monkeypatch.setattr(B, "_smi", lambda q: None)
    monkeypatch.setattr(B, "reference", lambda *a, **k: {})
    monkeypatch.setattr(B, "gpu_scene",
                        lambda gpu, smp, name, *a: seen.append(name) or ({}, {}))
    img, seed, conns = _scene("one")
    scenes_ = [("sq", "one", img, seed, conns)] + B.build_scenes(args)
    rows = [{"scene": s[0], "gpu": {}} for s in scenes_]
    args.cooldown = 0
    B.run_gpu_blocks(rows, scenes_, [], args)
    assert seen == ["sq"]


def test_factors_end_to_end_and_host_wall():
    """Beside the event-timed factor, the summary gives the factor
    against the GPU's end to end (pageable copy in, the pipeline, the
    copy back: the data starts in host memory) and its host wall time
    (launch to synchronize, the image already on the GPU)."""
    row = {"connectivities": [8], "cells": {
        "ch09_tile_t16_c8": _cell(0.08), "one_fill_paint_c8": _cell(0.2)},
        "gpu": {"ch07_c8": {"ms": 0.044, "connectivity": 8,
                            "e2e": {"ms": 0.60, "host_wall": {"ms": 0.09}}}}}
    tl = B.summarize(row, "one", [16])["tile_c8"][16]
    assert tl["gpu_x"] == pytest.approx(0.08 / 0.044)
    assert tl["gpu_x_e2e"] == pytest.approx(0.08 / 0.60)
    assert tl["gpu_x_host_wall"] == pytest.approx(0.08 / 0.09)


def test_small_scenes_get_cold_cache_cells(monkeypatch):
    """Before a GPU run the L2 is flushed; before a CPU call the image
    and the buffers stay hot. Scenes small enough to sit in the caches
    get cold twins of the headline cells (1 and the most threads, and
    the one-core like-for-like twin), flushed before every call."""
    args = _args()
    cells, _ = _cells("one", args)
    cold = {c["key"]: c for c in cells if c["meta"].get("cache") == "cold"}
    assert set(cold) == {"ch09_pixel_t1_c8_cold", "ch09_pixel_t2_c8_cold",
                         "ch09_tile_t1_c8_cold", "ch09_tile_t2_c8_cold",
                         "one_fill_paint_c8_cold"}
    assert all(c["max_calls"] == B.COLD_MAX_CALLS for c in cold.values())
    cells, _ = _cells("many", args)
    assert {c["key"] for c in cells if c["key"].endswith("_cold")} == {
        "ch09_labels_t1_cold", "ch09_labels_t2_cold", "one_label_paint_cold"}
    monkeypatch.setattr(B, "COLD_MAX_BYTES", 0)
    cells, _ = _cells("one", args)
    assert not any(c["key"].endswith("_cold") for c in cells)


def test_cold_cells_are_checked_and_flushed(monkeypatch):
    args = _args("--cpu-rounds", "1", "--max-calls", "3", "--round-s", "5")
    cells, _ = _cells("one", args)
    flushes = []
    real = B.flush_caches
    monkeypatch.setattr(B, "flush_caches",
                        lambda: flushes.append(1) or real())
    B.cpu_pass(cells, args)
    cold = [c for c in cells if c["key"].endswith("_cold")]
    # untimed, first timed, then every call of the round
    assert len(flushes) == sum(2 + c["calls"] for c in cold)
    assert all(B.cpu_record(c)["checks_ok"] for c in cells)


def test_cold_factors_are_labelled():
    row = {"connectivities": [8], "cells": {
        "ch09_tile_t16_c8": _cell(0.08), "ch09_tile_t16_c8_cold": _cell(0.2),
        "one_fill_paint_c8": _cell(0.3), "one_fill_paint_c8_cold": _cell(0.33)},
        "gpu": {"ch07_c8": {"ms": 0.044, "connectivity": 8}}}
    tl = B.summarize(row, "one", [16])["tile_c8"][16]
    assert tl["cache"] == "hot"
    assert tl["x_vs_one_core"] == pytest.approx(0.3 / 0.08)
    assert tl["cold"]["x_vs_one_core"] == pytest.approx(0.33 / 0.2)
    assert tl["cold"]["gpu_x"] == pytest.approx(0.2 / 0.044)


def test_rounds_run_as_often_forward_as_reversed():
    """Odd rounds reverse the cell order: an even count gives both
    orders the same weight in every median."""
    assert B.CPU_ROUNDS % 2 == 0
    assert B.parse_args([]).cpu_rounds == B.CPU_ROUNDS


def _drones():
    # 3 frames x 2 rounds; ch09 at 16 threads is 4x one core, the GPU
    # 0.1 ms per frame (e2e 1 ms)
    one = [[2.0, 2.2], [4.0, 4.0], [8.0, 8.8]]
    t16 = [[0.5, 0.55], [1.0, 1.0], [2.0, 2.2]]
    med = lambda s: [sorted(x)[len(x) // 2] if len(x) % 2 else
                     sum(sorted(x)[len(x) // 2 - 1:len(x) // 2 + 1]) / 2
                     for x in s]
    cpu = {"ch09_labels_t16": {"per_frame_samples_ms": t16,
                               "per_frame_median_ms": med(t16),
                               "side": "ch09", "threads": 16,
                               "cache": "hot"},
           "one_label_paint": {"per_frame_samples_ms": one,
                               "per_frame_median_ms": med(one),
                               "side": "one_core", "threads": 1,
                               "cache": "hot"}}
    gpu = {k: {"per_frame_median_ms": [0.1, 0.1, 0.1],
               "per_frame_e2e_median_ms": [1.0, 1.0, 1.0],
               "median_of_frame_medians_ms": 0.1, "max_frame_median_ms": 0.1,
               "side": "gpu", "checks_ok": True} for k in ("ch08_old",
                                                          "ch08")}
    return {"cpu": cpu, "gpu": gpu, "cpu_checks_ok": True}


def test_drones_have_a_summary():
    """Per frame: ch09 against the one-core twin (paired per round),
    against the GPU with the same idea and end to end; then the median,
    p90, min and max over the frames."""
    sm = B.summarize_drones(_drones())
    t16 = sm["ch09_labels_t16"]
    assert t16["x_vs_one_core"]["median"] == pytest.approx(4.0)
    assert t16["x_vs_one_core"]["n"] == 3
    assert t16["gpu_cell"] == "ch08_old"
    assert t16["gpu_x"]["median"] == pytest.approx(10.0)
    assert t16["gpu_x"]["max"] == pytest.approx(21.0)
    assert t16["gpu_x_e2e"]["median"] == pytest.approx(1.0)
    assert set(t16["gpu_x_other"]) == {"ch08"}
    assert sm["one_label_paint"]["gpu_x"]["median"] == pytest.approx(40.0)


def test_csv_has_the_drone_rows(tmp_path):
    import csv
    row = {"scene": "sq", "cells": {"one_fill_c8": {
        "ms": 1.0, "ms_min": 0.9, "ms_max": 1.1, "n": 6, "checks_ok": True,
        "side": "one_core", "threads": 1}}, "gpu": {}}
    path = tmp_path / "x.csv"
    B.write_csv(str(path), [row], _drones())
    got = list(csv.DictReader(open(path)))
    assert [r["scene"] for r in got] == ["sq"] + ["drones"] * 4
    d = {r["cell"]: r for r in got if r["scene"] == "drones"}
    assert float(d["ch09_labels_t16"]["ms"]) == pytest.approx(1.0)
    assert d["ch08_old"]["side"] == "gpu"


def test_summary_splits_method_cores_and_gpu():
    """x_vs_one_core mixes the method (bit tiles, a uint8 visited) with
    the core count: the summary gives the steps apart. One core's twin
    -> ch09 on one thread (the method) -> ch09 on every thread (the
    cores) -> the GPU with the same idea. Efficiency is per vCPU: the
    16 logical CPUs are not 16 equal cores."""
    row = {"connectivities": [8], "cells": {
        "ch09_tile_t1_c8": _cell(100.0), "ch09_tile_t16_c8": _cell(25.0),
        "one_fill_paint_c8": _cell(300.0)},
        "gpu": {"ch07_c8": {"ms": 5.0, "connectivity": 8}}}
    sm = B.summarize(row, "one", [1, 16])["tile_c8"]
    assert sm["steps"] == {
        "one_core_ms": 300.0, "x_method": pytest.approx(3.0),
        "ch09_t1_ms": 100.0, "x_cores": pytest.approx(4.0),
        "cores": 16, "ch09_ms": 25.0, "gpu_cell": "ch07_c8",
        "x_gpu": pytest.approx(5.0), "gpu_ms": 5.0}
    assert sm[16]["per_vcpu_efficiency"] == pytest.approx(0.25)
    assert "efficiency" not in sm[16]


def test_drone_references_live_only_in_the_drone_passes(monkeypatch):
    """The 240 frames' oracle maps and images (about 1 GB) are built for
    a drone pass and dropped after it, not kept through the 64 and
    81 Mpx scenes' passes."""
    img, _ = scenes5.random_blobs_scene(64, 48, 0.3, 1)
    frames = [{"key": "frame_000", "img": img}]
    seen = []

    class FakeGpu:
        device, sm_count, cc = "fake", 1, (8, 9)

    class FakeSampler:
        def stop(self):
            pass

    def fake_gpu_drones(gpu, sampler, fr, args):
        seen.append(all("ref" in f for f in fr))
        return {}, {}
    monkeypatch.setattr(B, "Gpu", FakeGpu)
    monkeypatch.setattr(B, "Sampler", FakeSampler)
    monkeypatch.setattr(B, "_smi", lambda q: None)
    monkeypatch.setattr(B, "gpu_drones", fake_gpu_drones)
    args = _args("--cooldown", "0")
    B.run_gpu_blocks([], [], frames, args)
    assert seen == [True]
    assert "ref" not in frames[0]
    args.threads = [1]
    args.cpu_rounds = 1
    dc, dr, ok = B.cpu_drones(frames, args)
    assert ok and "ref" not in frames[0]
    assert dc["one_label"]["per_frame_samples_ms"]


def _mask_folder(tmp_path, n=5, w=8, h=12):
    """n masks of w x h: mask i has one blob in a corner (touching two
    edges, so two cameras without a gutter would join) and i dots."""
    from PIL import Image
    for i in range(n):
        m = np.zeros((h, w), np.uint8)                       # [y, x]
        m[0:2, w - 2:w] = 255
        m[h - 2:h, 0:2] = 255
        for d in range(i):
            m[4, 2 * d] = 255
        Image.fromarray(m).save(tmp_path / f"frame_{i:03d}.png")
    return str(tmp_path)


def test_cameras_scene_keeps_every_cameras_blobs_apart(tmp_path):
    """The frame of n cameras: every mask scaled to the camera size,
    red on white, a white gutter between neighbours, and exactly the
    cameras' blobs (no blob joins its neighbour's)."""
    d = _mask_folder(tmp_path)
    img, meta = B.cameras_scene(d, n=4, cols=2, size=(16, 24), gutter=1)
    assert img.shape == (2 * 16 + 1, 2 * 24 + 1, 3)
    assert meta["source_size"] == [8, 12] and meta["rows"] == 2
    assert [f["file"] for f in meta["frames"]] == [
        "frame_000.png", "frame_001.png", "frame_002.png", "frame_003.png"]
    assert [f["n_blobs"] for f in meta["frames"]] == [2, 3, 4, 5]
    assert meta["n_blobs"] == 14
    red = (img[..., 0] == 255) & (img[..., 1] == 0) & (img[..., 2] == 0)
    white = img.min(axis=2) == 255
    assert np.all(red | white)
    assert not red[16].any() and not red[:, 24].any()        # the gutters
    # a camera is its mask at twice the size
    cam = B.mask_image(str(tmp_path / "frame_001.png"))
    again = np.repeat(np.repeat(cam, 2, axis=0), 2, axis=1)
    assert np.array_equal(img[17:33, 0:24], again)


def test_cameras_scene_without_a_gutter_is_refused(tmp_path):
    """Corner blobs of two neighbours touch without a gutter: the frame
    would hold fewer blobs than its cameras, and the build stops."""
    d = _mask_folder(tmp_path)
    with pytest.raises(RuntimeError, match="blobs"):
        B.cameras_scene(d, n=4, cols=2, size=(8, 12), gutter=0)


def test_cameras_run_only_when_named(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "SCENE_INPUTS", {})
    monkeypatch.setattr(B, "cameras_scene", lambda d, n: (
        np.full((2, 2, 3), 255, np.uint8), {"cameras": n}))
    default = B.build_scenes(_args("--scenes", "dispatch", "--drones-dir", str(tmp_path)))
    assert not any(s[0].startswith("cameras") for s in default)
    assert not any(s[0].startswith("cameras") for s in B.build_scenes(_args("--drones-dir", str(tmp_path))))
    named = B.build_scenes(_args("--scenes", "cameras_4", "cameras_6", "--drones-dir", str(tmp_path)))
    assert [(s[0], s[1], s[4]) for s in named] == [("cameras_4", "many", (8,)), ("cameras_6", "many", (8,))]
    assert B.SCENE_INPUTS == {"cameras_4": {"cameras": 4}, "cameras_6": {"cameras": 6}}


def test_camera_grid_is_full_and_near_square():
    """39 cameras keep the measured 13 x 3 wall; no count leaves a slot
    empty (an empty slot would be megapixels no camera sent)."""
    assert B.camera_cols(39) == 13
    assert B.camera_cols(64) == 8
    assert B.camera_cols(50) == 10
    assert B.camera_cols(80) == 10
    for n in (39, 50, 64, 80):
        assert n % B.camera_cols(n) == 0
