"""Bronze / silver / gold pipeline for NFL Big Data Bowl 2027, using DuckDB.

    pip install duckdb
    python medallion-pipeline.py --data nfl-bdb-27-data --db bdb.duckdb
"""
import argparse
import re
from pathlib import Path
import duckdb

SOURCES = ["combine_results", "combine_tracking", "game_tracking_2023",
           "game_tracking_2024", "game_tracking_2025", "games",
           "player_career_successes", "player_play", "players"]

# Columns that must stay text even if their values look numeric
TEXT_COLS = {"event_id", "game_clock", "play_description", "event", "route_ran",
             "coverage_assignment", "coverage_assignment_at_snap"}

SMOOTH_HALF_WINDOW = 2     # 2 frames each side = 5-frame average
MIN_DRILL_COVERAGE = 0.60  # share of a position group, required in every draft year
MIN_GROUP_PLAYERS = 10     # position groups smaller than this get no model table (RB has 2)

# Same drill, different spelling across draft years. Confirmed: each pair never
# appears in the same year under both names (except OVER_THE_SHOULDER_ADJUST in 2023).
DRILL_ALIASES = {
    "SPEED_OUT_LEFT": "SPEED_OUT_ROUTE_LEFT",
    "OVER_THE_SHOULDER_ADJUST": "OVER_SHOULDER_ADJUST",
    "PASS_PRO-MIRROR_DRILL": "PASS_PRO_MIRROR_DRILL",
    "LINE": "LINE_DRILL",
}
ALIAS_CASE = ("CASE drill_name "
              + " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in DRILL_ALIASES.items())
              + " ELSE drill_name END")


def build_bronze(con, data_dir):
    """Raw copy of each CSV: every column is text, nothing is changed."""
    for name in SOURCES:
        path = (data_dir / f"{name}.csv").as_posix().replace("'", "''")
        con.execute(f"""
            CREATE OR REPLACE TABLE bronze.{name} AS
            SELECT * FROM read_csv('{path}', header=true, all_varchar=true,
                                   delim=',', quote='"', escape='"')
        """)
        print(f"bronze.{name}: {count(con, 'bronze.' + name):,} rows")


def count(con, table):
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def typed_select(con, table):
    """Return a SELECT that turns 'NA'/'' into NULL and casts each column.
    Types are inferred from ALL rows, not a sample."""
    cols = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
    clean = {c: f"""nullif(nullif(trim("{c}"), 'NA'), '')""" for c in cols}
    types = ["BOOLEAN", "BIGINT", "DOUBLE", "DATE", "TIMESTAMP"]

    checks = []
    for c in cols:
        v = clean[c]
        checks.append(f"count({v})")
        checks.append(f"count(*) FILTER (WHERE upper({v}) IN ('TRUE','FALSE'))")
        checks.append(f"count(*) FILTER (WHERE regexp_full_match({v}, '-?[0-9]+'))")
        checks.append(f"count(TRY_CAST({v} AS DOUBLE))")
        checks.append(f"count(*) FILTER (WHERE regexp_full_match({v}, '[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}'))")
        checks.append(f"count(*) FILTER (WHERE regexp_matches({v}, '^[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}T') AND TRY_CAST({v} AS TIMESTAMP) IS NOT NULL)")
    stats = con.execute(f"SELECT {', '.join(checks)} FROM {table}").fetchone()

    exprs = []
    for i, c in enumerate(cols):
        n, *matches = stats[i * 6: i * 6 + 6]
        if c in TEXT_COLS:
            dtype = "VARCHAR"
        elif n == 0:
            dtype = "DOUBLE"
        else:
            dtype = next((t for t, m in zip(types, matches) if m == n), "VARCHAR")
        exprs.append(f'TRY_CAST({clean[c]} AS {dtype}) AS "{c}"')
    return f"SELECT DISTINCT {', '.join(exprs)} FROM {table}"


def position_group(col):
    return f"""CASE
        WHEN {col} IN ('T','G','C','OL','OT','OG','INTERIOR_LINE') THEN 'OL'
        WHEN {col} IN ('DE','DT','NT','DL','EDGE') THEN 'DL_EDGE'
        WHEN {col} IN ('LB','ILB','OLB','MLB') THEN 'LB'
        WHEN {col} IN ('CB','S','FS','SS','DB','SAF') THEN 'DB'
        WHEN {col} IN ('WR','SLOT_WR') THEN 'WR'
        WHEN {col} IN ('RB','FB','HB') THEN 'RB'
        ELSE {col} END"""


def build_silver(con):
    for name in SOURCES:
        con.execute(f"CREATE OR REPLACE TEMP TABLE t_{name} AS {typed_select(con, 'bronze.' + name)}")

    con.execute(f"""
    CREATE OR REPLACE TABLE silver.players AS
    SELECT *, {position_group('nfl_position')} AS position_group,
           draft_round IS NULL AS is_undrafted,
           date_diff('day', birth_date, make_date(draft_year, 4, 27)) / 365.25 AS approx_age_at_draft
    FROM t_players;

    CREATE OR REPLACE TABLE silver.combine_results AS
    SELECT *, {position_group('combine_position')} AS position_group,
           703 * combine_weight / pow(combine_height, 2) AS bmi,
           combine_weight * 200 / pow(forty, 4) AS speed_score
    FROM t_combine_results;

    CREATE OR REPLACE TABLE silver.player_career_successes AS
    SELECT *,
           career_offensive_snaps + career_defensive_snaps AS career_scrimmage_snaps,
           career_games_started / nullif(career_games_active, 0) AS start_rate,
           ap_all_pro_1st_team + ap_all_pro_2nd_team + pro_bowl_original_ballot > 0 AS has_honor
    FROM t_player_career_successes;

    CREATE OR REPLACE TABLE silver.games AS
    SELECT *, visitor_team_abbr || ' @ ' || home_team_abbr AS matchup,
           season_type = 'REG' AS is_regular_season
    FROM t_games;

    CREATE OR REPLACE TABLE silver.player_play AS
    SELECT p.* EXCLUDE (visitor_team_win_probility_added),
           p.visitor_team_win_probility_added AS visitor_team_win_probability_added,
           {position_group('p.lined_up_position')} AS position_group,
           coalesce(p.play_nullified_by_penalty = 'Y', false) AS is_nullified,
           CASE p.pass_result WHEN 'C' THEN 'complete' WHEN 'I' THEN 'incomplete'
                WHEN 'IN' THEN 'interception' WHEN 'S' THEN 'sack'
                WHEN 'R' THEN 'scramble' ELSE p.pass_result END AS pass_result_desc,
           split_part(p.game_clock, ':', 1)::INT * 60
             + split_part(p.game_clock, ':', 2)::INT AS game_clock_seconds,
           p.yards_after_catch - p.expected_yards_after_catch AS yac_over_expected
    FROM t_player_play p;

    -- drill_name is standardized (see DRILL_ALIASES); the original is kept in drill_name_raw
    CREATE OR REPLACE TABLE silver.combine_tracking AS
    WITH renamed AS (
        SELECT *, drill_name AS drill_name_raw FROM t_combine_tracking
    ), fixed AS (
        SELECT * REPLACE ({ALIAS_CASE} AS drill_name) FROM renamed
    ), smoothed AS (
        SELECT *, avg(s) OVER (
                   PARTITION BY event_id, entity_type, nfl_id, drill_name, attempt
                   ORDER BY time
                   ROWS BETWEEN {SMOOTH_HALF_WINDOW} PRECEDING
                            AND {SMOOTH_HALF_WINDOW} FOLLOWING) AS s_smooth
        FROM fixed
    )
    SELECT *, s * 2.04545 AS speed_mph,
           epoch(time) - epoch(min(time) OVER rep) AS seconds_from_start,
           (s_smooth - lag(s_smooth) OVER ordered)
               / nullif(epoch(time) - epoch(lag(time) OVER ordered), 0) AS signed_accel
    FROM smoothed
    WINDOW rep AS (PARTITION BY event_id, entity_type, nfl_id, drill_name, attempt),
           ordered AS (PARTITION BY event_id, entity_type, nfl_id, drill_name, attempt ORDER BY time);

    -- One table for all seasons. The *_std columns assume raw coordinates are NOT
    -- already flipped so the offense moves right. Verify by plotting a few plays.
    CREATE OR REPLACE TABLE silver.game_tracking AS
    WITH raw AS (
        SELECT * FROM t_game_tracking_2023
        UNION ALL BY NAME SELECT * FROM t_game_tracking_2024
        UNION ALL BY NAME SELECT * FROM t_game_tracking_2025
    ), direction AS (
        SELECT game_id, play_id, any_value(play_direction) AS play_direction
        FROM t_player_play GROUP BY ALL
    )
    SELECT r.*, g.season, g.season_type, d.play_direction,
           r.s * 2.04545 AS speed_mph,
           CASE WHEN d.play_direction = 'left' THEN 120 - r.x ELSE r.x END AS x_std,
           CASE WHEN d.play_direction = 'left' THEN 160/3 - r.y ELSE r.y END AS y_std,
           CASE WHEN d.play_direction = 'left' THEN (r.o + 180) % 360 ELSE r.o END AS o_std,
           CASE WHEN d.play_direction = 'left' THEN (r.dir + 180) % 360 ELSE r.dir END AS dir_std
    FROM raw r
    LEFT JOIN silver.games g USING (game_id)
    LEFT JOIN direction d USING (game_id, play_id);
    """)


def build_gold(con):
    con.execute("""
    -- One row per Combine rep
    CREATE OR REPLACE TABLE gold.combine_rep AS
    SELECT nfl_id, draft_year, event_id, drill_type, drill_name, attempt,
           max(seconds_from_start) AS duration_s,
           sum(dis) AS distance_yd,
           max(s_smooth) AS max_speed,
           arg_max(seconds_from_start, s_smooth) AS time_to_max_speed,
           max(signed_accel) AS max_accel,
           greatest(-min(signed_accel), 0) AS max_decel
    FROM silver.combine_tracking
    WHERE entity_type = 'PLAYER'
    GROUP BY ALL;

    -- One row per player and drill
    CREATE OR REPLACE TABLE gold.combine_player_drill AS
    SELECT nfl_id, drill_type, drill_name, count(*) AS reps,
           max(max_speed) AS best_max_speed,
           median(max_accel) AS median_max_accel,
           median(max_decel) AS median_max_decel
    FROM gold.combine_rep
    GROUP BY ALL;

    -- One row per player per regular-season play (includes pre-snap frames)
    CREATE OR REPLACE TABLE gold.game_player_play_movement AS
    SELECT season, game_id, play_id, nfl_id,
           max(s) AS max_speed, max(a) AS max_accel, sum(dis) AS distance_yd
    FROM silver.game_tracking
    WHERE season_type = 'REG' AND nfl_id IS NOT NULL
    GROUP BY ALL;

    -- Regular season only, nullified plays removed
    CREATE OR REPLACE TABLE gold.player_season AS
    WITH plays AS (
        SELECT p.*, g.season
        FROM silver.player_play p
        JOIN silver.games g USING (game_id)
        WHERE g.is_regular_season AND NOT p.is_nullified
    ), stats AS (
        SELECT nfl_id, season,
               count(*) AS plays,
               count(DISTINCT game_id) AS games,
               sum(target::INT) AS targets,
               sum(rec_yards) AS rec_yards,
               sum(rush_yards) AS rush_yards,
               avg(separation_at_pass_forward) AS avg_separation,
               avg(yac_over_expected) AS avg_yac_over_expected,
               sum(tackle::INT) AS tackles,
               sum(sack::INT) AS sacks,
               avg(pressure_allowed::INT) AS pressure_allowed_rate,
               avg(player_get_off) AS avg_get_off
        FROM plays GROUP BY ALL
    ), movement AS (
        SELECT m.nfl_id, m.season,
               quantile_cont(m.max_speed, 0.95) AS p95_play_max_speed,
               quantile_cont(m.max_accel, 0.95) AS p95_play_max_accel
        FROM gold.game_player_play_movement m
        SEMI JOIN plays USING (game_id, play_id, nfl_id)
        GROUP BY ALL
    )
    SELECT * FROM stats LEFT JOIN movement USING (nfl_id, season);

    -- One row per player: the starting point for modelling
    CREATE OR REPLACE TABLE gold.player_model AS
    WITH combine AS (
        -- Pooled over all drills. Use combine_player_drill for drill-specific work.
        SELECT nfl_id, sum(reps) AS combine_reps,
               max(best_max_speed) AS combine_top_speed,
               max(median_max_accel) AS combine_accel,
               max(median_max_decel) AS combine_decel
        FROM gold.combine_player_drill GROUP BY nfl_id
    ), nfl AS (
        SELECT nfl_id, sum(plays) AS reg_plays, count(*) AS seasons_played,
               max(p95_play_max_speed) AS game_top_speed_p95
        FROM gold.player_season GROUP BY nfl_id
    )
    SELECT p.*,
           r.* EXCLUDE (nfl_id, draft_year, position_group),
           k.* EXCLUDE (nfl_id),
           c.* EXCLUDE (nfl_id),
           n.* EXCLUDE (nfl_id),
           -- Seasons available since the draft, including ones with no snaps
           last.season - p.draft_year + 1 AS eligible_seasons,
           coalesce(n.reg_plays, 0) / nullif(last.season - p.draft_year + 1, 0)
               AS reg_plays_per_season,
           coalesce(rk.plays, 0) AS rookie_reg_plays
    FROM silver.players p
    LEFT JOIN silver.combine_results r USING (nfl_id)
    LEFT JOIN silver.player_career_successes k USING (nfl_id)
    LEFT JOIN combine c USING (nfl_id)
    LEFT JOIN nfl n USING (nfl_id)
    CROSS JOIN (SELECT max(season) AS season FROM silver.games
                WHERE is_regular_season) last
    LEFT JOIN gold.player_season rk
           ON rk.nfl_id = p.nfl_id AND rk.season = p.draft_year;
    """)


def build_position_tables(con):
    """One wide modelling table per position group, using well-covered drills only."""
    side = "(^|_)(LEFT|RIGHT)(_|$)"
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE reps AS
    SELECT r.*, p.position_group,
           trim(regexp_replace(drill_name, '{side}', '_'), '_') AS drill,
           nullif(regexp_extract(drill_name, '{side}', 2), '') AS side
    FROM gold.combine_rep r
    JOIN silver.players p USING (nfl_id)
    WHERE p.position_group IS NOT NULL;

    CREATE OR REPLACE TABLE gold.combine_drill_coverage AS
    WITH totals AS (
        SELECT position_group, draft_year, count(DISTINCT nfl_id) AS group_players
        FROM reps GROUP BY ALL
    ), drills AS (
        SELECT DISTINCT position_group, drill FROM reps
    ), counts AS (
        SELECT position_group, drill, draft_year, count(DISTINCT nfl_id) AS players
        FROM reps GROUP BY ALL
    )
    SELECT position_group, drill,
           sum(coalesce(c.players, 0)) AS players,
           sum(coalesce(c.players, 0)) / sum(t.group_players) AS overall_coverage,
           min(coalesce(c.players, 0) / t.group_players) AS min_year_coverage,
           min(coalesce(c.players, 0) / t.group_players) >= {MIN_DRILL_COVERAGE} AS is_kept
    FROM drills d
    JOIN totals t USING (position_group)
    LEFT JOIN counts c USING (position_group, drill, draft_year)
    GROUP BY position_group, drill;
    """)

    metrics = ["top_speed", "accel", "decel", "time_to_top_speed"]
    aggs = {"top_speed": "max(max_speed)", "accel": "median(max_accel)",
            "decel": "median(max_decel)", "time_to_top_speed": "median(time_to_max_speed)"}
    by_side = ", ".join(f"{a} AS {m}" for m, a in aggs.items())
    gaps = ", ".join(
        f"abs(max({m}) FILTER (WHERE side = 'LEFT') - max({m}) FILTER (WHERE side = 'RIGHT'))"
        f" AS {m}_lr_gap" for m in metrics)
    pcts = ", ".join(
        f"CASE WHEN {m} IS NOT NULL THEN percent_rank() OVER (PARTITION BY position_group, drill, "
        f"draft_year, {m} IS NULL ORDER BY {m}) END AS {m}_pct" for m in metrics)

    con.execute(f"""
    CREATE OR REPLACE TABLE gold.combine_drill_features AS
    WITH merged AS (
        SELECT position_group, nfl_id, draft_year, drill, count(*) AS reps, {by_side}
        FROM reps GROUP BY ALL
    ), sides AS (
        SELECT nfl_id, drill, side, {by_side}
        FROM reps WHERE side IS NOT NULL GROUP BY ALL
    ), gap AS (
        SELECT nfl_id, drill, {gaps} FROM sides GROUP BY ALL
    )
    SELECT *, {pcts}
    FROM merged LEFT JOIN gap USING (nfl_id, drill);
    """)

    # Remove position tables from earlier runs
    old = con.execute("""SELECT table_name FROM duckdb_tables()
                         WHERE schema_name = 'gold' AND table_name LIKE 'model!_%' ESCAPE '!'""")
    for (name,) in old.fetchall():
        con.execute(f'DROP TABLE gold."{name}"')

    groups = con.execute(f"""SELECT position_group FROM silver.players
                            WHERE position_group IS NOT NULL
                            GROUP BY 1 HAVING count(*) >= {MIN_GROUP_PLAYERS} ORDER BY 1""").fetchall()
    for (group,) in groups:
        drills = [r[0] for r in con.execute(
            """SELECT drill FROM gold.combine_drill_coverage
               WHERE position_group = ? AND is_kept ORDER BY drill""", [group]).fetchall()]
        columns = []
        for drill in drills:
            mirrored = con.execute(
                """SELECT count(DISTINCT side) = 2 FROM reps
                   WHERE position_group = ? AND drill = ?""", [group, drill]).fetchone()[0]
            features = ["reps"] + metrics + [f"{m}_pct" for m in metrics]
            if mirrored:
                features += [f"{m}_lr_gap" for m in metrics]
            for f in features:
                columns.append(f"max(d.{f}) FILTER (WHERE d.drill = '{drill}') "
                               f'AS "{drill.lower()}__{f}"')

        table = "model_" + re.sub(r"[^a-z0-9]+", "_", group.lower())
        extra = (", " + ", ".join(columns)) if columns else ""
        con.execute(f"""
        CREATE TABLE gold."{table}" AS
        WITH drill_wide AS (
            SELECT p.nfl_id{extra}
            FROM silver.players p
            LEFT JOIN gold.combine_drill_features d USING (nfl_id)
            WHERE p.position_group = '{group}'
            GROUP BY p.nfl_id
        )
        SELECT m.* EXCLUDE (combine_reps, combine_top_speed, combine_accel, combine_decel),
               w.* EXCLUDE (nfl_id)
        FROM gold.player_model m
        JOIN drill_wide w USING (nfl_id)
        """)
        print(f"gold.{table}: {count(con, 'gold.' + table)} players, {len(drills)} drills kept")


def check_keys(con):
    """Warn if a table that should be one row per key is not."""
    keys = {
        "silver.players": "nfl_id",
        "silver.combine_results": "nfl_id",
        "silver.player_career_successes": "nfl_id",
        "silver.games": "game_id",
        "silver.player_play": "game_id, play_id, nfl_id",
        "silver.game_tracking": "game_id, play_id, nfl_id, time",
        "gold.player_model": "nfl_id",
    }
    for table, key in keys.items():
        dupes = count(con, f"(SELECT {key} FROM {table} GROUP BY {key} HAVING count(*) > 1)")
        print(f"{table}: {count(con, table):,} rows, {'OK' if not dupes else f'{dupes:,} DUPLICATE KEYS'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".", type=Path)
    ap.add_argument("--db", default="bdb.duckdb")
    args = ap.parse_args()

    con = duckdb.connect(args.db)
    for schema in ("bronze", "silver", "gold"):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    build_bronze(con, args.data)
    build_silver(con)
    build_gold(con)
    build_position_tables(con)
    check_keys(con)
    con.close()


if __name__ == "__main__":
    main()