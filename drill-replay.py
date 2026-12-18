"""Build an interactive replay of combine drill reps at the extremes of each metric.

For every drill and metric (top speed, peak acceleration, peak deceleration, drill
time) this picks the K highest and K lowest reps from gold.combine_rep, pulls their
10 Hz tracking from silver.combine_tracking, and writes one self-contained HTML file
that plays the reps side by side.

    python drill-replay.py --db bdb.duckdb --out drill-replay.html --k 3
"""
import argparse
import json
from pathlib import Path
import duckdb

YD_S_TO_MPH = 2.04545

# value is the gold.combine_rep column; scale converts it to the displayed unit.
METRICS = {
    "max_speed": dict(label="Top speed", unit="mph", scale=YD_S_TO_MPH, dec=1,
                      hi="Highest top speed", lo="Lowest top speed"),
    "max_accel": dict(label="Peak acceleration", unit="yd/s²", scale=1.0, dec=1,
                      hi="Highest peak acceleration", lo="Lowest peak acceleration"),
    "max_decel": dict(label="Peak deceleration", unit="yd/s²", scale=1.0, dec=1,
                      hi="Highest peak deceleration", lo="Lowest peak deceleration"),
    "duration_s": dict(label="Drill time", unit="s", scale=1.0, dec=2,
                       hi="Longest drill time", lo="Shortest drill time"),
}


def best_per_player(rs, m):
    """Each player's best rep for metric m (fastest time, otherwise the highest value)."""
    best = {}
    for r in rs:
        if r[m] is None:
            continue
        cur = best.get(r["nfl_id"])
        better = cur is None or (r[m] < cur[m] if m == "duration_s" else r[m] > cur[m])
        if better:
            best[r["nfl_id"]] = r
    return best.values()


def pick_extremes(con, k):
    """Return reps keyed by event_id and, per drill and metric, the high/low slots."""
    rows = con.execute("""
        SELECT c.event_id, c.nfl_id, c.drill_name, c.attempt, c.draft_year, p.display_name,
               p.nfl_position, p.position_group, c.max_speed, c.max_accel, c.max_decel, c.duration_s
        FROM gold.combine_rep c JOIN silver.players p USING (nfl_id)
        WHERE c.drill_name IS NOT NULL
    """).fetchall()
    cols = ["event_id", "nfl_id", "drill", "attempt", "year", "name", "pos", "group"] + list(METRICS)
    reps = [dict(zip(cols, r)) for r in rows]

    by_drill = {}
    for r in reps:
        by_drill.setdefault(r["drill"], []).append(r)

    drills, chosen = {}, set()
    for drill, all_rs in by_drill.items():
        groups = {"ALL": all_rs}
        for r in all_rs:
            if r["group"]:
                groups.setdefault(r["group"], []).append(r)
        drills[drill] = {"n": {}, "metrics": {}}
        for group, rs in groups.items():
            n = len({r["nfl_id"] for r in rs})
            if n < 2:
                continue
            drills[drill]["n"][group] = n
            drills[drill]["metrics"][group] = {}
            for m in METRICS:
                ranked = sorted(best_per_player(rs, m), key=lambda r: (-r[m], r["event_id"]))
                kk = min(k, len(ranked) // 2)
                if kk < 1:
                    continue
                hi = [(r["event_id"], i + 1) for i, r in enumerate(ranked[:kk])]
                lo = [(r["event_id"], len(ranked) - i) for i, r in
                      enumerate(reversed(ranked[-kk:]))]
                drills[drill]["metrics"][group][m] = {"hi": hi, "lo": lo, "of": len(ranked)}
                chosen.update(e for e, _ in hi + lo)
    return {r["event_id"]: r for r in reps if r["event_id"] in chosen}, drills


def load_frames(con, event_ids):
    """Player frames [x, y, mph, accel] and ball frames per event, in time order."""
    rows = con.execute("""
        SELECT event_id, entity_type, epoch(time) AS t, x, y, s_smooth, signed_accel
        FROM silver.combine_tracking
        WHERE list_contains(?::VARCHAR[], event_id)
        ORDER BY event_id, time
    """, [list(event_ids)]).fetchall()
    players, balls = {}, {}
    for event_id, kind, t, x, y, s, a in rows:
        if kind == "BALL":
            balls.setdefault(event_id, {})[t] = (x, y)
        else:
            players.setdefault(event_id, []).append((t, x, y, s, a))
    return players, balls


def build(con, k):
    chosen, drills = pick_extremes(con, k)
    players, balls = load_frames(con, chosen)

    reps, index = [], {}
    for event_id, r in chosen.items():
        frames = players.get(event_id)
        if not frames:
            continue
        ball = balls.get(event_id)
        speed = [(f[3] or 0.0) for f in frames]
        accel = [(f[4] or 0.0) for f in frames]
        peak = {
            "max_speed": speed.index(max(speed)),
            "max_accel": accel.index(max(accel)),
            "max_decel": accel.index(min(accel)),
            "duration_s": len(frames) - 1,
        }
        index[event_id] = len(reps)
        reps.append({
            "name": r["name"], "pos": r["pos"], "yr": r["year"], "att": r["attempt"],
            "f": [[round(f[1], 2), round(f[2], 2), round(s * YD_S_TO_MPH, 1), round(a, 1)]
                  for f, s, a in zip(frames, speed, accel)],
            "b": ([[round(ball[f[0]][0], 2), round(ball[f[0]][1], 2)] if f[0] in ball else None
                   for f in frames] if ball else None),
            "peak": peak,
            "m": {m: round(r[m] * METRICS[m]["scale"], 3) for m in METRICS},
        })

    out = {}
    for drill, d in drills.items():
        by_group = {}
        for group, ms in d["metrics"].items():
            metrics = {}
            for m, slots in ms.items():
                hi = [[index[e], rank] for e, rank in slots["hi"] if e in index]
                lo = [[index[e], rank] for e, rank in slots["lo"] if e in index]
                if hi and lo:
                    metrics[m] = {"hi": hi, "lo": lo, "of": slots["of"]}
            if metrics:
                by_group[group] = metrics
        if by_group:
            out[drill] = {"n": d["n"], "metrics": by_group}
    return {"metrics": METRICS, "drills": out, "reps": reps, "dt": 0.1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="bdb.duckdb")
    ap.add_argument("--out", default="drill-replay.html")
    ap.add_argument("--k", type=int, default=3, help="reps shown at each end")
    args = ap.parse_args()

    con = duckdb.connect(args.db, read_only=True)
    data = build(con, args.k)
    con.close()

    template = (Path(__file__).parent / "drill-replay-template.html").read_text()
    html = template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    Path(args.out).write_text(html)
    print(f"{args.out}: {len(data['drills'])} drills, {len(data['reps'])} reps, "
          f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
