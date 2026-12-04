"""Backblaze layout for the replay demo (src/simulator/topology.py)."""

from __future__ import annotations

import polars as pl

from src.simulator.topology import (
    PODS_PER_VAULT,
    SLOTS_PER_POD,
    TOME_MIN_HEALTHY,
    UNPLACED_DC,
    build_fleet_simulator,
    layout_drives,
    place_drives,
    read_topology,
)

HEADER = (
    "date,serial_number,model,capacity_bytes,failure,datacenter,cluster_id,vault_id,pod_id,"
    "pod_slot_num,is_legacy_format\n"
)


def _csv(path, rows):
    path.write_text(
        HEADER
        + "".join(
            f"2026-07-17,{s},{m},1,0,{dc},000,{v},{p},{slot},false\n"
            for s, m, dc, v, p, slot in rows
        )
    )
    return path


def _topo(rows):
    return pl.DataFrame(
        rows,
        schema=["drive_id", "raw_model", "datacenter", "vault", "pod", "slot"],
        orient="row",
        schema_overrides={"pod": pl.Int32, "slot": pl.Int32},
    )


def test_read_topology_prefers_a_row_that_names_the_slot(tmp_path):
    first = _csv(tmp_path / "a.csv", [("X", "M1", "phx1", "1000", "03", "")])
    later = _csv(
        tmp_path / "b.csv",
        [("X", "M1", "phx1", "1000", "03", "0007"), ("Y", "M2", "sac0", "2000", "01", "0002")],
    )
    topo = read_topology([first, later, tmp_path / "missing.csv"])
    x = topo.filter(pl.col("drive_id") == "X").row(0, named=True)
    assert (x["pod"], x["slot"]) == (3, 7)
    assert topo.height == 2


def test_place_drives_seats_slotless_drives_in_their_own_pod():
    topo = _topo([("A", "m", "phx1", "1000", 0, 0), ("B", "m", "phx1", "1000", 0, None)])
    placed = place_drives(["A", "B", "Z"], topo)
    b = placed.filter(pl.col("drive_id") == "B").row(0, named=True)
    assert (b["datacenter"], b["vault"], b["pod"]) == ("phx1", "1000", 0)
    assert b["slot"] == 1  # the first free slot
    z = placed.filter(pl.col("drive_id") == "Z").row(0, named=True)
    assert z["datacenter"] == UNPLACED_DC
    assert placed["drive_idx"].to_list() == list(range(3))


def test_a_drive_whose_slot_was_refilled_shares_it_and_is_drawn_on_top():
    full = [(f"S{k}", "m", "phx1", "1000", 0, k) for k in range(SLOTS_PER_POD)]
    topo = _topo([*full, ("FAILED", "m", "phx1", "1000", 0, None)])
    placed = place_drives([r[0] for r in full] + ["FAILED"], topo)
    failed = placed.filter(pl.col("drive_id") == "FAILED").row(0, named=True)
    assert failed["datacenter"] == "phx1"
    # after every seated drive of the pod, so its pixel wins
    assert failed["drive_idx"] == placed.height - 1


def test_layout_gives_every_seated_drive_its_own_pixel():
    rows = [
        (f"D{v}{p}{s}", "m", "phx1", f"{1000 + v}", p, s)
        for v in range(3)
        for p in range(2)
        for s in range(3)
    ]
    placed, height, width, labels = layout_drives(place_drives([r[0] for r in rows], _topo(rows)))
    assert placed.select("row", "col").unique().height == placed.height
    assert placed["row"].max() < height and placed["col"].max() < width
    assert labels[0]["name"] == "phx1" and labels[0]["drives"] == len(rows)


def test_fewer_tiles_per_row_make_the_map_narrower_and_taller():
    rows = [(f"D{v}", "m", "phx1", f"{1000 + v}", 0, 0) for v in range(8)]
    placed = place_drives([r[0] for r in rows], _topo(rows))
    _, wide_h, wide_w, _ = layout_drives(placed, tiles_per_row=8)
    _, tall_h, tall_w, _ = layout_drives(placed, tiles_per_row=4)
    assert tall_w == wide_w // 2 and tall_h > wide_h


def test_simulator_uses_pods_as_nodes_vaults_as_domains_tomes_as_groups():
    rows = [(f"D{p}", "m", "phx1", "1000", p, 5) for p in range(PODS_PER_VAULT)]
    sim = build_fleet_simulator(place_drives([r[0] for r in rows], _topo(rows)))
    group = sim.replication_groups["phx1/1000/tome05"]
    assert len(group.drive_ids) == PODS_PER_VAULT
    assert group.min_healthy_drives == TOME_MIN_HEALTHY
    assert sim.nodes["phx1/1000/pod03"].failure_domain == "phx1/1000"
    assert sim.quorum_ok_after_drain("D0")


def test_a_drive_alone_in_its_tome_can_be_drained():
    sim = build_fleet_simulator(place_drives(["A"], _topo([("A", "m", "phx1", "1000", 0, 0)])))
    assert sim.replication_groups["phx1/1000/tome00"].min_healthy_drives == 0
    assert sim.quorum_ok_after_drain("A")
