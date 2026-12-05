#!/usr/bin/env python3
"""Rank undervisited games by their chance of reaching 100k visits soon.

The model blends two fixed linear scorers (a ridge regression and a
logistic regression) over 66 hand-built features describing each game's
visit trajectory, engagement, and age, plus a market-wide drift term
that also decides how many games to return.
"""

# A small, deterministic ranker: same snapshot in, same ranking out.
import json
import math
import os
import statistics
import sys

RIDGE = [4.830693, -0.041189, -0.13017, -0.133597, -0.041215, 0.701909,
         0.184834, -0.08377, -0.062596, 0.018349, -0.110564, 0.137033,
         0.132179, 0.159129, -0.013714, -0.037669, 0.124438, -0.454975,
         -0.098782, -0.207008, 0.192007, 0.100816, 0.11401, 0.059739,
         0.102649, 0.019107, 0.088142, 0.090529, 0.047411, 0.02836,
         -0.065186, 0.001901, -0.005858, -0.059617, -0.016506, -0.046102,
         -0.13017, -0.041215, 0.033939, 0.108739, -0.048053, -0.048852,
         0.246542, 0.184834, -0.138969, -0.08377, -0.034284, -0.352939,
         -0.237999, -0.173275, 0.030466, 0.031547, -0.020982, 0.037205,
         -0.053385, 0.052064, 0.019225, 0.037874, 0.032115, -0.113004,
         0.029864, 0.036039, 0.031864, -0.087358, -0.187259, 0.181944,
         0.603731]

LOGREG = [7.450319, 0.140457, 0.133377, -0.829498, 0.799788, 0.357462,
          1.27533, -0.377059, 0.05831, -0.477099, -0.116649, -2.255547,
          0.825524, -0.417003, -0.830396, -3.541889, -1.038884, -0.521464,
          -1.140201, -0.963906, 3.842579, -0.255915, 0.80995, -0.423174,
          0.062255, 0.734198, 0.853661, -0.009189, 0.390635, 0.648095,
          2.837985, 0.051864, -0.045144, 0.02556, -0.137968, 0.164586,
          0.133377, 0.799788, -0.463604, 0.439624, -0.360423, -0.424309,
          0.808247, 1.27533, -0.677881, -0.377059, -0.660234, -1.398804,
          0.713478, -0.867051, -0.038892, 3.026873, -0.359388, -0.398933,
          0.020836, 0.334603, 1.105283, 1.650936, 0.128861, -0.798023,
          -0.092285, -0.145431, -0.091232, -0.445732, 1.791937, -0.557826,
          -4.064066]


def padded_daily(game):
    """Return the last 14 daily visit counts, left-padded with zeros."""
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    daily = daily[-14:]
    return [0.0] * (14 - len(daily)) + daily


def market_drift(games):
    """Median week-over-week log growth across established games."""
    ratios = []
    for game in games:
        if float(game.get("days_since_release") or 0) < 14:
            continue
        daily = padded_daily(game)
        first_week = sum(daily[:7])
        if first_week <= 0:
            continue
        ratios.append(math.log((sum(daily[7:]) + 20) / (first_week + 20)))
    if not ratios:
        return 0.0
    return statistics.median(ratios)


def slope_window(daily, lo):
    """OLS slope of log(v + 5) against day index, for positive days >= lo."""
    points = [(i, math.log(v + 5)) for i, v in enumerate(daily)
              if i >= lo and v > 0]
    if len(points) < 3:
        return 0.0
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    denom = sum((p[0] - mean_x) ** 2 for p in points)
    if denom == 0:
        return 0.0
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / denom


def has_slope_points(daily, lo):
    return sum(1 for i, v in enumerate(daily) if i >= lo and v > 0) >= 3


def mean(values):
    return sum(values) / len(values)


def build_features(game, daily, drift, ranks):
    """Assemble the 66 model features for one eligible game."""
    age = float(game.get("days_since_release") or 0)
    vis = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    fav = favorites / max(1.0, vis)
    sess = float(game.get("avg_session_min") or 0)
    d = daily

    last3 = sum(d[11:]) / 3
    last7 = sum(d[7:]) / 7
    first7 = sum(d[:7]) / 7
    last1 = d[13]
    mx = max(d)
    tot = sum(d)

    slope = slope_window(d, 0)
    slope7 = slope_window(d, 7) if has_slope_points(d, 7) else slope

    need = (100000 - vis) / 30
    pace = math.log((last3 + 10) / need)

    def proj(s):
        s = min(0.20, max(-0.05, s))
        if abs(s) < 1e-6:
            total = last3 * 30
        else:
            total = last3 * math.exp(s) * (math.exp(30 * s) - 1) / (math.exp(s) - 1)
        return math.log((total + 100) / max(1000.0, 100000 - vis))

    diffs = [math.log1p(d[i + 1]) - math.log1p(d[i]) for i in range(13)
             if d[i] > 0 and d[i + 1] > 0]
    if diffs:
        diff_mean = mean(diffs)
        diff_std = math.sqrt(mean([(x - diff_mean) ** 2 for x in diffs]))
        diff_min = min(diffs)
        diff_max = max(diffs)
    else:
        diff_std = diff_min = diff_max = 0.0

    streak = 0
    for i in range(13, 0, -1):
        if d[i] >= d[i - 1] and d[i] > 0:
            streak += 1
        else:
            break

    log_sess = math.log1p(sess)
    log_age = math.log1p(age)

    return [
        math.log1p(vis),
        math.log1p(last3),
        math.log1p(last7),
        math.log1p(last1),
        pace,
        slope * 10,
        slope7 * 10,
        math.log((sum(d[11:]) + 30) / (sum(d[4:7]) + 30)),
        math.log((sum(d[7:]) + 70) / (sum(d[:7]) + 70)),
        math.log((sum(d[11:]) + 30) / (sum(d[8:11]) + 30)),
        fav * 10,
        log_sess,
        fav * log_sess * 5,
        log_age,
        1.0 if age <= 3 else 0.0,
        1.0 if age <= 7 else 0.0,
        mx / max(1.0, tot),
        math.log1p(mx),
        sum(1 for v in d if v == 0) / 14,
        drift * 5,
        slope * 10 * drift * 5,
        pace * slope * 10,
        fav * 10 * slope * 10,
        log_sess * slope * 5,
        math.log((last3 + 10) / (first7 + 10)),
        proj(slope),
        proj(slope7),
        proj(slope * 0.6),
        math.log1p(favorites),
        (last3 - last7) / max(50.0, last7),
        math.log1p(mean(d[0:3])),
        math.log1p(mean(d[3:7])),
        math.log1p(mean(d[7:10])),
        math.log1p(mean(d[10:12])),
        math.log1p(mean(d[12:14])),
        math.log1p(mean(d[11:14])),
        math.log1p(mean(d[13:14])),
        math.log((sum(d[12:14]) + 20) / (sum(d[10:12]) + 20)),
        math.log((sum(d[11:14]) + 20) / (sum(d[7:11]) + 20)),
        math.log((sum(d[7:14]) + 20) / (sum(d[0:7]) + 20)),
        math.log((sum(d[10:14]) + 20) / (sum(d[6:10]) + 20)),
        math.log((d[13] + 20) / (sum(d[11:13]) + 20)),
        slope_window(d, 0) * 10,
        slope_window(d, 4) * 10,
        slope_window(d, 7) * 10,
        slope_window(d, 10) * 10,
        diff_std,
        diff_min,
        diff_max,
        streak / 7,
        math.log(fav + 0.001),
        sess / 10,
        min(sess, 30) / 10,
        fav * sess,
        1.0 if fav > 0.08 else 0.0,
        1.0 if sess > 18 else 0.0,
        min(age, 60) / 30,
        1.0 if age > 30 else 0.0,
        log_age * fav * 5,
        pace * fav * 10,
        pace * log_sess,
        math.log1p(last3) * drift * 5,
        math.log1p(vis) * drift * 2,
        ranks[0],
        ranks[1],
        ranks[2],
    ]


def rank_positions(keys):
    """Stable ascending rank of each key, scaled to 0..1."""
    n = len(keys)
    order = sorted(range(n), key=lambda i: keys[i])
    ranks = [0.0] * n
    for position, index in enumerate(order):
        ranks[index] = position / max(1, n - 1)
    return ranks


def z_scores(values):
    if not values:
        return []
    center = mean(values)
    spread = math.sqrt(mean([(v - center) ** 2 for v in values]))
    if spread == 0:
        return [0.0] * len(values)
    return [(v - center) / spread for v in values]


def rank_games(snapshot):
    games = snapshot.get("games") or []
    drift = market_drift(games)

    if drift < -0.08:
        limit = 0
    elif drift > 0.10:
        limit = 10
    elif drift > 0:
        limit = 7
    else:
        limit = 4

    eligible = []
    for game in games:
        if float(game.get("visits") or 0) < 25000:
            eligible.append((game, padded_daily(game)))
    if limit == 0 or not eligible:
        return []

    rank_last3 = rank_positions([sum(d[11:]) for _, d in eligible])
    rank_ratio = rank_positions(
        [math.log((sum(d[11:]) + 30) / (sum(d[:7]) + 70)) for _, d in eligible])
    rank_vis = rank_positions(
        [float(game.get("visits") or 0) for game, _ in eligible])

    ridge_scores = []
    logreg_scores = []
    for i, (game, daily) in enumerate(eligible):
        features = build_features(
            game, daily, drift,
            (rank_last3[i], rank_ratio[i], rank_vis[i]))
        ridge_scores.append(
            RIDGE[0] + sum(w * f for w, f in zip(RIDGE[1:], features)))
        logreg_scores.append(
            LOGREG[0] + sum(w * f for w, f in zip(LOGREG[1:], features)))

    z_ridge = z_scores(ridge_scores)
    z_logreg = z_scores(logreg_scores)
    blend = [0.7 * z_ridge[i] + 0.3 * z_logreg[i]
             for i in range(len(eligible))]

    order = sorted(range(len(eligible)), key=lambda i: blend[i], reverse=True)
    return [eligible[i][0].get("id") for i in order[:limit]]


def process(text):
    snapshot = json.loads(text)
    return json.dumps({"ranked": rank_games(snapshot)})


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as handle:
            result = process(handle.read())
        with open(argv[2], "w", encoding="utf-8") as handle:
            handle.write(result + "\n")
    elif os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        for name in sorted(os.listdir("/input")):
            if not name.endswith(".in"):
                continue
            with open(os.path.join("/input", name), "r", encoding="utf-8") as handle:
                result = process(handle.read())
            out_name = name[:-len(".in")] + ".out"
            with open(os.path.join("/output", out_name), "w", encoding="utf-8") as handle:
                handle.write(result + "\n")
    else:
        sys.stdout.write(process(sys.stdin.read()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
