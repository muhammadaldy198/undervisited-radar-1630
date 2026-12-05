# Undervisited Radar

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1630/rank.svg)](https://github.com/muhammadaldy198/undervisited-radar-1630)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1630/reward.svg)](https://github.com/muhammadaldy198/undervisited-radar-1630)

Ranks little-visited games by how likely they are to break out to
100,000 visits within the next 30 days.

## Approach

Only games with fewer than 25,000 visits are eligible. Each eligible
game is described by 66 features built from its last 14 days of daily
visits (shorter histories are left-padded with zeros), its total
visits, favorites, average session length, and age:

- **Pace and projection** — recent daily visit rates against the rate
  needed to reach 100k in 30 days, plus exponential-growth projections
  of the next 30 days at several trend estimates.
- **Trend** — least-squares slopes of log daily visits over the full
  window and recent sub-windows, week-over-week and shorter-window
  growth ratios, and the current upward streak.
- **Engagement** — favorites per visit, session length, and their
  interactions with trend and pace.
- **Shape and volatility** — peak-day share, zero days, and the spread
  of day-to-day log changes.
- **Relative standing** — each game's percentile among the eligible
  set by recent visits, growth ratio, and total visits.

A market-wide drift term — the median week-over-week log growth of
established games — feeds several interaction features and also sets
how many games to return: none when the market is contracting sharply,
and more when it is expanding.

Two fixed linear models, a ridge regression and a logistic regression,
score every eligible game. Their scores are z-scored across the
eligible set and blended 70/30; games are returned in descending
blended-score order.

## Usage

Python 3, standard library only.

```sh
# File to file
python3 main.py input.json output.json

# Or stdin to stdout
python3 main.py < input.json
```

If an `/input` directory exists and no file arguments are given, every
`*.in` file there is processed into a matching `*.out` file under
`/output`.

Input is a snapshot object with a `games` list; each game carries
`id`, `name`, `visits`, `favorites`, `avg_session_min`,
`days_since_release`, and `daily_visits`. Output is
`{"ranked": [ids]}`.

## License

MIT — see [LICENSE](LICENSE).
