<p><picture>
  <source media="(max-width: 600px)" srcset="docs/cover-mobile.svg">
  <img src="docs/cover.svg" width="100%" alt="xG Lab: how likely is this shot to go in? Shots at Euro 2024 sized by goal probability, goals in white. Data: StatsBomb.">
</picture></p>

# xG Lab: goal probability from where everyone stands

[![CI](https://github.com/ssivitskii/xg-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ssivitskii/xg-lab/actions/workflows/ci.yml) · [Русская версия](README.ru.md)

**Demo: [ssivitskii.github.io/xg-lab](https://ssivitskii.github.io/xg-lab/)**

Expected goals (xG) is the probability that a shot becomes a goal. Besides distance, angle and shot type, this
neural network gets the coordinates of every player at the moment of the shot and works out for itself who is in
the way. It is trained on shots from the 2015/16 Premier League, La Liga, Serie A and Ligue 1 (the network on the
site also uses 34 Bundesliga matches from that season and 386 Barcelona and Arsenal matches from 2003–2017).
It is tested on international tournaments from 2018–2025, men's and women's, which the model never saw. A short
course project for the Machine Learning course at ITMO University.

![The Shot section: players are dragged around the pitch while the goal changes as the shooter sees it; then the shot and the danger map](docs/shot-en.gif)

| Section | What you can do |
|---|---|
| Shot | Move the shooter, the goalkeeper and the defenders and watch xG and each player's contribution change; turn on the danger map, which shows xG from every point of the pitch with this line-up; see the goal through the shooter's eyes; play the shot out |
| Match | Pick a tournament match, see its shot map and cumulative xG, replay it minute by minute, play it 10,000 times from the xG of its shots |
| Goalkeepers | A ranking by post-shot xG: how many goals a goalkeeper saved above average and where the shots against them went; how much of such a ranking is skill and how much is luck |
| Model | How the network is built, its test quality and its limits |

The network runs right in the browser: the forward pass is rewritten in TypeScript and matches PyTorch to within
1e-6 (`web/tests`).

![The Match section: the Euro 2024 final minute by minute, with shots, cumulative xG and the score](docs/match-en.gif)

## Main results

- The network (attention over player positions, with every shot also scored as its mirror image across the pitch;
  variant C) beats StatsBomb's commercial xG on all four tests combined: log loss 0.2416 against 0.2462, a
  difference of −0.0045 [−0.0075; −0.0016], p = 0.005 after Holm's correction. The network without mirroring
  already had almost all of this lead (about −0.0036); mirroring adds −0.0010, which is not significant after the
  correction. On the men's tournaments of 2021–2024 alone the difference from StatsBomb is within the margin of
  error, and I set the hypothesis about the combined test when I already knew the results of the separate tests
  (see "Mirroring across the pitch"). On recent men's club seasons, 2020–2024, held out until the end of the
  second round, the network is level with StatsBomb: log loss 0.2856 against 0.2864, a difference of −0.0008
  [−0.0054; +0.0036].
- The second round (attack context, network size, an ensemble with CatBoost) gave no significant gain on the
  holdout: the best candidate, an ensemble of the network and CatBoost, scored −0.0015 against the network,
  p = 0.078 after Holm's correction.
- The third round, 386 more Barcelona and Arsenal matches in training, gave −0.0004…−0.0005 on two holdouts,
  within the margin of error. By a rule set in advance, the site switched to this network (see "Third round").
- Without mirroring, on men's tournaments the network over player positions, CatBoost and StatsBomb xG cannot be
  told apart by log loss (0.2452, 0.2462 and 0.2461): a model built on one season of open data keeps up with a
  commercial one.
- CatBoost is consistently better than logistic regression. It is the only difference that survives Holm's
  correction on the main test and repeats on independent tournaments.
- The network's lead over CatBoost on women's tournaments (p = 0.054 after correction) was checked on the
  independent 2019 Women's World Cup and Women's Euro 2022 with a hypothesis set in advance, and was not confirmed.
- Post-shot xG, which knows where in the goal the ball is heading, explains the outcome of a shot on target far
  better than pre-shot xG (ROC-AUC 0.88 against 0.76 on men's tournaments). Even so, over the 2015/16 season only
  7 goalkeepers out of 102 can be told apart from an average one, and chance alone would give about 5.
- A goalkeeper's ranking over one season is about 9% skill and the rest is chance; for shooters' "goals minus xG"
  it is 12%. Such rankings become half skill only after hundreds or thousands of shots, which means many seasons.

Stack: Python (pandas, scikit-learn, CatBoost, PyTorch), TypeScript and Vite without a framework, GitHub Actions.

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data). Published results must credit StatsBomb as
the source and show their logo.

![StatsBomb](web/public/statsbomb.png)

## Running it

The whole pipeline is `make setup` and `make all` (about 3 h 30 min on a CPU): data, report tables, site data and
the site build, followed by the `make check` checks: linter, Python and TypeScript tests, browser tests. Step by step:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/load_shots.py   # ~3900 matches incl. women's clubs, the extra test and holdouts -> data/raw_shots/ (~260 MB)
.venv/bin/python src/features.py     # features -> data/shots.csv
.venv/bin/python src/baseline.py     # baselines and metrics
.venv/bin/python src/trees.py        # tree, forest, boosting, feature importance (~2 min)
.venv/bin/python src/plots.py        # calibration and plots -> figures/
.venv/bin/python src/nets.py         # MLP and attention, 3 seeds each (~6 min on a CPU)
.venv/bin/python src/improve.py --cv --test C  # mirroring and other steps: selection on leagues, then tests (~70 min)
.venv/bin/python src/improve2.py --cv --final  # second round and its holdout (~1 h)
.venv/bin/python src/improve3.py --cv --final  # more club matches, a new holdout (~45 min)
.venv/bin/python src/export_web.py    # network weights and tournament shots for the simulator -> web/public/data
.venv/bin/python src/psxg.py          # post-shot xG, goalkeeper ranking, skill or luck -> keepers.json, skill.json (~6 min)
.venv/bin/python src/women.py         # experiment with women's clubs and fine-tuning (~12 min)
.venv/bin/python -m pytest -q tests
```

## Data

| Sample | Competitions | Matches | Shots (with penalties) | Goals |
|---|---|---|---|---|
| train | Premier League, La Liga, Serie A, Ligue 1, 2015/16 | 1517 | 37,888 | 3,869 |
| train_more | Bundesliga 2015/16: the open data only has Leverkusen's matches (used only for the network on the site) | 34 | 840 | 90 |
| test_men | Euro 2020, World Cup 2022, AFCON 2023, Euro 2024, Copa América 2024 | 250 | 6,157 | 730 |
| test_women | Women's World Cup 2023, Women's Euro 2025 | 95 | 2,591 | 307 |
| extra_men | World Cup 2018 (extra test) | 64 | 1,706 | 183 |
| extra_women | Women's World Cup 2019, Women's Euro 2022 (extra test) | 83 | 2,195 | 234 |
| holdout_men | Ligue 1 2021/22 and 2022/23, Bundesliga 2023/24, La Liga 2020/21, MLS 2023, ISL 2021/22 (second-round holdout) | 248 | 6,528 | 767 |
| train_extra | La Liga 2004/05–2014/15 and 2016/17 (Barcelona's matches), Premier League 2003/04 (Arsenal's matches); only for the network on the site | 386 | 9,465 | 1,292 |
| holdout_laliga | La Liga 2017/18–2019/20, Barcelona's matches (third-round holdout) | 103 | 2,610 | 325 |

Penalties are excluded from training and evaluation. Features: distance and viewing angle of the goal, body part,
type of shot and pass, situation flags, and the opponents' positions at the moment of the shot (defenders between
the ball and the goal, where the goalkeeper stands).

## Baselines

Trained on 4 leagues, without penalties.

| Model | Men's tournaments: log loss / ROC-AUC | Women's tournaments: log loss / ROC-AUC |
|---|---|---|
| Constant | 0.305 / 0.500 | 0.311 / 0.500 |
| Logistic regression: distance + angle | 0.277 / 0.730 | 0.285 / 0.712 |
| Logistic regression: all features | 0.251 / 0.795 | 0.256 / 0.788 |
| StatsBomb xG (reference) | 0.246 / 0.801 | 0.253 / 0.793 |

In a leave-one-league-out check within 2015/16, logistic regression on all features reaches ROC-AUC 0.787–0.821,
StatsBomb xG 0.795–0.833.

## Trees and ensembles

Tree depth and the forest's leaf size were tuned with leave-one-league-out on the 2015/16 leagues only, and the
number of boosting trees by early stopping on 15% of the training matches. The tournaments play no part in tuning.

| Model | Men's tournaments: log loss / ROC-AUC | Women's tournaments: log loss / ROC-AUC |
|---|---|---|
| Logistic regression: all features | 0.251 / 0.795 | 0.256 / 0.788 |
| Decision tree (depth 6) | 0.262 / 0.765 | 0.269 / 0.762 |
| Random forest (leaf ≥ 20) | 0.252 / 0.790 | 0.261 / 0.778 |
| HistGradientBoosting | 0.246 / 0.800 | 0.255 / 0.788 |
| CatBoost | 0.246 / 0.803 | 0.255 / 0.787 |
| StatsBomb xG (reference) | 0.246 / 0.801 | 0.253 / 0.793 |

Log loss difference, CatBoost minus the other model, 95% bootstrap interval over matches:

| | against logistic regression | against StatsBomb |
|---|---|---|
| Men's tournaments | −0.0048 [−0.0077; −0.0021] | +0.0001 [−0.0035; +0.0034] |
| Women's tournaments | −0.0010 [−0.0056; +0.0041] | +0.0019 [−0.0075; +0.0097] |

On men's tournaments CatBoost is significantly better than logistic regression and level with StatsBomb xG. On
women's tournaments (2.5 thousand shots) the differences between models are within the margin of error.

Feature importance: by permutation importance on men's tournaments the viewing angle of the goal leads, followed by
the distance to the nearest opponent, the distance from goalkeeper to shooter, the body part and the number of
defenders between the ball and the goal. Distance to goal scores low because it is correlated with the angle and
the goalkeeper's position: shuffling one of several correlated features understates its contribution. The random
forest's MDI, in contrast, favours continuous features with many thresholds.

## The data in charts

![Shot map](figures/shot_map.png)

![Share of goals by distance and angle](figures/distance_angle.png)

Logistic regression on distance and angle alone follows the overall trend well but underrates point-blank shots:
in the nearest bin (~3 yards) it gives about 60%, while the actual figure is 71%.

## Calibration

![Calibration on the tournaments](figures/calibration.png)

| Model | Men: ECE / goals vs total xG | Women: ECE / goals vs total xG |
|---|---|---|
| Logistic regression: distance + angle | 0.018 / 533 vs 595 | 0.031 / 231 vs 279 |
| Logistic regression: all features | 0.008 / 533 vs 564 | 0.009 / 231 vs 236 |
| CatBoost | 0.006 / 533 vs 552 | 0.014 / 231 vs 229 |
| StatsBomb xG | 0.007 / 533 vs 537 | 0.013 / 231 vs 228 |

ECE is the weighted average gap between prediction and outcome over 10 quantile bins. The geometry-only model
overstates expected goals by 12% for men and 21% for women, especially in the top bin: without knowing where the
goalkeeper and defenders are, it overrates "comfortable" positions. Models that know the shot context are calibrated
about as well as StatsBomb xG. The women's bins are noisy, with ~250 shots in each.

For individual tournaments, "goals minus StatsBomb xG" stays within ±1.5 standard deviations (Euro 2024: 98 goals
against 111 xG, World Cup 2022: 152 against 138, Women's Euro 2025: 95 against 83). That is within chance, and says
nothing about how well a tournament's teams "finished".

## Neural networks

- **MLP**: the same features as logistic regression, two hidden layers of 64 and 32, ReLU, dropout 0.2, AdamW.
- **Attention: raw positions**: shot features without the hand-made positional ones, plus the coordinates of every
  player at the moment of the shot. One self-attention layer over the players, then attention pooling with a query
  from the shot. A learned "empty" token handles shots with no recorded positions.
- **Attention: + hand-made features**: the same, plus the hand-made positional features.

Each network was trained with 3 seeds and early stopping on 15% of the training matches; the table shows the
average prediction over seeds.

| Model | Men: log loss / ROC-AUC | Women: log loss / ROC-AUC |
|---|---|---|
| MLP | 0.247 / 0.803 | 0.256 / 0.789 |
| Attention: raw positions | 0.245 / 0.805 | 0.249 / 0.800 |
| Attention: + hand-made features | 0.245 / 0.807 | 0.252 / 0.794 |
| CatBoost | 0.246 / 0.803 | 0.255 / 0.787 |
| StatsBomb xG | 0.246 / 0.801 | 0.253 / 0.793 |

Log loss difference from CatBoost, 95% bootstrap over matches:

| | Men's tournaments | Women's tournaments |
|---|---|---|
| MLP | +0.0006 [−0.0018; +0.0031] | +0.0005 [−0.0034; +0.0041] |
| Attention: raw positions | −0.0008 [−0.0035; +0.0019] | **−0.0059 [−0.0106; −0.0012]** |
| Attention: + hand-made features | −0.0007 [−0.0031; +0.0016] | −0.0028 [−0.0070; +0.0012] |

Log loss varies between seeds by 0.0005–0.0017, less than the difference between models on women's tournaments.

Holm's correction over the report's ten paired comparisons (the three rows above, plus CatBoost against logistic
regression and StatsBomb xG, on two tests; the p-value is twice the share of bootstrap samples on the other side of
zero): only CatBoost − logistic regression for men stays significant (p = 0.002, corrected 0.020). Attention −
CatBoost for women: p = 0.006, corrected 0.054.

Calibrating attention over raw positions: the logit temperature was fitted by log loss on the same 15% of training
matches as early stopping (T = 0.97–1.00). Total xG drops from 582 to 571 for men (533 goals) and from 247 to 241
for women (231 goals), log loss −0.0002 [−0.0004; +0.0000]. The rest of the gap is a shift between leagues and
tournaments, not the network's calibration: StatsBomb xG understates the 2015/16 leagues by 4% (3433 against 3569
goals) and is accurate on tournaments, so the same situations are converted less often at tournaments.

Conclusions:
- On men's tournaments all the networks are level with CatBoost and StatsBomb xG, with differences within the margin
  of error.
- Attention over raw positions, with no hints from hand-made features, extracts at least as much information from
  the player coordinates as those features carry.
- On the women's tournaments of 2023–2025 attention over raw positions beats CatBoost, but after Holm's correction
  the difference is borderline (p = 0.054), and it did not repeat on the extra test (see below). The advantage of
  attention on women's football is not confirmed.
- Even with temperature the network overstates total xG: 571 against 533 goals for men and 241 against 231 for women
  (CatBoost gives 552 and 229).

### Extra test: World Cup 2018, Women's World Cup 2019, Women's Euro 2022

Complete StatsBomb Open Data tournaments that are not in the main test (samples `extra_men` and
`extra_women`). The models are the same, trained on the 2015/16 leagues; the comparisons and the hypothesis were set
before the run.

| Test | Logistic regression | CatBoost | Attention | StatsBomb xG |
|---|---|---|---|---|
| World Cup 2018 (64 matches, 1638 shots) | 0.2369 | 0.2338 | 0.2342 | 0.2373 |
| Women's World Cup 2019 and Euro 2022 (83 matches, 2152 shots) | 0.2457 | 0.2356 | 0.2351 | 0.2450 |

- The main check failed: attention − CatBoost for women is −0.0005 [−0.0051; +0.0042], p = 0.83. On the main and
  extra tests together it is −0.0034 [−0.0066; −0.0000], p = 0.049, or 0.39 after Holm's correction.
- CatBoost beats logistic regression here too: −0.0101 [−0.0162; −0.0046] for women, corrected 0.005; −0.0031
  [−0.0084; +0.0023] for men. Together with the main test it is −0.0045 for men, corrected 0.010.
- On these tournaments CatBoost and attention are better than StatsBomb xG (CatBoost −0.0094 [−0.0195; −0.0012] for
  women, corrected 0.22), although on the 2021–2025 tournaments they are level. The open data does not show why.
- Attention's total xG is again above the number of goals: 162 against 135 for men and 218 against 203 for women
  (no temperature applied; CatBoost gives 149 and 204).

### What attention looks at

![Attention and removing players](figures/attention.png)

On the left is the attention pooling weight of each player, on the right how much xG changes if that player is
removed. The shots shown are test shots with medium xG where removing one player changes the prediction most.

- Attention weights are spread almost evenly (0.07–0.12 at most per player). After the self-attention layer the
  tokens are already mixed, so an attention weight cannot be read as a player's importance.
- Removing a player says more: take away a defender standing right in front of the shooter and xG rises by +0.52
  (Euro 2024) and +0.31 (World Cup 2022). The network found the blocking defender on its own.
- Remove the goalkeeper and xG in the second example falls by 0.12, which makes no sense. There are almost no
  line-ups without a goalkeeper in training, so this input is out of distribution and such a removal cannot be trusted.

## Mirroring across the pitch

`src/improve.py`. An attempt to improve attention over raw positions. Each step was added to the previous one:

- **B**: 34 Bundesliga 2015/16 matches in training (sample `train_more`, +2% shots);
- **C**: mirroring across the pitch. In training each shot is mirrored with probability 1/2 (players' sideways offset
  changes sign, left and right foot swap), and the prediction is the average logit of the shot and its mirror image;
- **D**: an auxiliary head for the shot outcome (goal / save / block / miss) with weight 0.5 in the loss.

Selection uses the 2015/16 leagues only, leave-one-league-out: the network learns from three leagues and predicts the
fourth. The rule was set before the run: a step stays if log loss over the four held-out leagues together is lower
than for the last variant kept, and lower in at least three leagues out of four.

| Held-out league | A: base | B | C | D | StatsBomb xG |
|---|---|---|---|---|---|
| Premier League | 0.2546 | 0.2552 | 0.2548 | 0.2543 | 0.2529 |
| La Liga | 0.2568 | 0.2561 | 0.2551 | 0.2554 | 0.2555 |
| Serie A | 0.2279 | 0.2280 | 0.2274 | 0.2264 | 0.2299 |
| Ligue 1 | 0.2568 | 0.2563 | 0.2556 | 0.2581 | 0.2567 |
| Together | 0.2486 | 0.2485 | 0.2478 | 0.2481 | 0.2484 |

B − A −0.0001 [−0.0006; +0.0004], better in 2 leagues: dropped. C − A −0.0008 [−0.0014; −0.0001], better in 3
leagues: kept. D − C +0.0002 [−0.0004; +0.0009]: dropped. C was chosen, and it includes the Bundesliga too: its
contribution is about zero, and mirroring without the Bundesliga was not evaluated separately. StatsBomb xG was
most likely trained on these leagues as well, so comparing with it here is not fair.

One run of C on all tournaments, trained on all leagues and the Bundesliga:

| Test | A: base | C | StatsBomb xG | C − StatsBomb | C − A |
|---|---|---|---|---|---|
| Men 2021–2024 | 0.2452 | **0.2435** | 0.2461 | −0.0026 [−0.0062; +0.0007] | −0.0017 [−0.0031; −0.0003] |
| Women 2023–2025 | 0.2492 | **0.2489** | 0.2534 | −0.0045 [−0.0122; +0.0021] | −0.0003 [−0.0025; +0.0022] |
| World Cup 2018 | **0.2339** | 0.2342 | 0.2373 | −0.0031 [−0.0094; +0.0032] | +0.0003 [−0.0018; +0.0025] |
| Women 2019–2022 | 0.2348 | **0.2339** | 0.2450 | −0.0111 [−0.0204; −0.0030] | −0.0009 [−0.0029; +0.0012] |
| All four together | 0.2426 | **0.2416** | 0.2462 | **−0.0045 [−0.0075; −0.0016]** | −0.0010 [−0.0019; −0.0001] |

The hypothesis set before the run: C − StatsBomb xG < 0 on all four tests together. It was confirmed: p < 0.001, or
0.005 after Holm's correction for the table's ten comparisons.

- Base A was already better than StatsBomb xG on all tests together without mirroring (about −0.0036); mirroring
  added −0.0010. The sign agrees with validation, but after Holm's correction it is not significant (p = 0.27).
- The combined test was chosen when the results of the separate tests were already known, so this confirmation is not
  fully independent. The women's tournaments of 2019–2022 influence the total most.
- On the men's tournaments of 2021–2024 alone the gain over StatsBomb xG is within the margin of error.
- Total xG is overstated more than by StatsBomb xG: 571 against 533 goals for men (StatsBomb gives 537) and 239
  against 231 for women (228).

## Second round: attack context, network size, an ensemble and a fresh holdout

`src/improve2.py`. By this point all four earlier tests had been seen, so recent men's club seasons from StatsBomb
Open Data were held out for the final check (sample `holdout_men`, 248 matches, 6446 shots): Ligue 1 2021/22 and
2022/23, Bundesliga 2023/24, La Liga 2020/21 and MLS 2023, where every match features one team (PSG, Leverkusen,
Barcelona, Inter Miami), and the whole Indian Super League 2021/22. This sample was not opened before the final run.

Steps on top of variant C, each added to the last one kept:

- **E**: attack context from match events before the shot (`load_shots.context_features`): a rebound (the same team
  shot no more than 5 s earlier), length of possession, number of completed passes in it, how far the ball moved
  towards goal in 10 s;
- **F**: network width d = 64 instead of 32; **G**: two self-attention layers instead of one; **H**: 5 seeds
  instead of 3;
- **ensemble**: the average logits of the network and CatBoost, with a CatBoost weight of 0.25, 0.5 or 0.75.

Selection is leave-one-league-out on the 2015/16 leagues by the same rule as in the first round. The ensemble weight
was tuned on the same predictions, so its score here is slightly optimistic; the holdout takes care of that.

| Held-out league | C | E | F | G | H | CatBoost | Ensemble, w = 0.5 |
|---|---|---|---|---|---|---|---|
| Premier League | 0.2548 | 0.2565 | 0.2556 | 0.2550 | 0.2544 | 0.2546 | 0.2533 |
| La Liga | 0.2551 | 0.2571 | 0.2560 | 0.2558 | 0.2552 | 0.2565 | 0.2543 |
| Serie A | 0.2274 | 0.2271 | 0.2273 | 0.2280 | 0.2273 | 0.2293 | 0.2270 |
| Ligue 1 | 0.2556 | 0.2570 | 0.2561 | 0.2573 | 0.2556 | 0.2542 | 0.2534 |
| Together | 0.2478 | 0.2490 | 0.2483 | 0.2486 | 0.2477 | 0.2483 | **0.2466** |

E − C +0.0012 [+0.0006; +0.0018], F − C +0.0005 [+0.0001; +0.0009], G − C +0.0008 [+0.0004; +0.0011]: worse.
H − C −0.0001 [−0.0003; +0.0001], better in 2 leagues: dropped. The ensemble with weight 0.5 (the best of three) − C
−0.0012 [−0.0017; −0.0007], better in all 4 leagues: kept.

- A rebound is a strong signal by itself: in the 2015/16 leagues 21% of such shots end in a goal, against 9% of the
  rest. Yet logistic regression on shot and positional features gains almost nothing from context (log loss by league
  changes by −0.0002…+0.0006): what makes a rebound dangerous, a close shot and a goalkeeper out of position, is
  already visible in the positions.
- Wider and deeper networks transfer worse to another league, probably because ~29 thousand shots from three leagues
  are too few for them.

The final run: trained on the 2015/16 leagues and the 2015/16 Bundesliga. The hypotheses were set before the run,
with Holm's correction for two.

| Holdout, 6446 shots, 706 goals | log loss | ROC-AUC | Total xG |
|---|---|---|---|
| C | 0.2856 | 0.785 | 684 |
| Ensemble of C and CatBoost | **0.2841** | 0.788 | 665 |
| StatsBomb xG | 0.2864 | 0.786 | 645 |

- Ensemble − C: −0.0015 [−0.0030; −0.0001], p = 0.039, 0.078 after Holm's correction: **not confirmed**.
- Ensemble − StatsBomb xG: −0.0023 [−0.0069; +0.0017], p = 0.26: **not confirmed**.
- For reference, outside the hypotheses: network C − StatsBomb xG on the holdout is −0.0008 [−0.0054; +0.0036]. On
  recent club data the network is level with StatsBomb, not better. The first round's lead on the combined test did
  not repeat here.
- Seasons differ: in La Liga 2020/21 (Barcelona) all our models are clearly worse than StatsBomb (0.3064 for the
  ensemble against 0.2968), in Ligue 1 2022/23 and the ISL they are better. On the earlier tests, ensemble − C is
  −0.0003 [−0.0012; +0.0006] over all four together.
- Network C stayed without the ensemble: the ensemble needs CatBoost in the browser, and its advantage was not
  confirmed.

## Third round: more men's club matches

`src/improve3.py`. Wider and deeper networks lost in the second round, so the next step is more data. Network C is
additionally trained on all the other club seasons in StatsBomb Open Data that have player positions: La Liga
2004/05–2014/15 and 2016/17 and the Premier League 2003/04 (sample `train_extra`, 386 matches, 9345 shots without
penalties; in the open data these are only Barcelona's and Arsenal's matches). The last three La Liga seasons,
2017/18–2019/20 (`holdout_laliga`, 103 matches, 2583 shots), were held out until the final run. The `holdout_men`
sample was opened in the second round; here it is looked at a second time, for a different variant.

Selection is leave-one-league-out on the 2015/16 leagues by the same rule: "C + extra data" − C −0.0001
[−0.0007; +0.0005], better in 3 leagues out of 4. Formally it passes, but the gain is almost zero (combined log loss
is 0.2478 for both networks), and in La Liga it is −0.00001. The selection is also biased in favour of the new
network: when La Liga or the Premier League 2015/16 is held out, it learns from other seasons of the same league
(Barcelona, Arsenal) and C does not; "better" came out in exactly these leagues and in Ligue 1.

The final run: hypotheses set before the run, Holm's correction for two.

| Holdout | C | C + extra data | StatsBomb xG | C + extra data − C | Holm p |
|---|---|---|---|---|---|
| La Liga 2017–2020, 2583 shots | 0.2934 | **0.2930** | 0.2973 | −0.0004 [−0.0022; +0.0014] | 0.81 |
| Recent men's seasons 2020–2024, 6446 shots | 0.2856 | **0.2851** | 0.2864 | −0.0005 [−0.0017; +0.0007] | 0.81 |

- The gain from extra data is not confirmed: both differences are small and within the margin of error.
- The switching rule set in advance (selection passed, and log loss lower than C on both holdouts) is met, so the
  site runs on the "C + extra data" network. The risk is small: on the earlier tests it is no worse either (−0.0004
  [−0.0013; +0.0004] over all four together). Total xG on the earlier tests came closer to the number of goals (1155
  against 1180 for C, with 1102 goals), while on the holdouts the understatement grew: 293 against 301 with 302 goals
  in La Liga 2017–2020, and 663 against 684 with 706 in the recent seasons.
- The new data is biased: every match has the same strong team in it. A gain on Barcelona's matches may mean that the
  network simply learned Barcelona better. This applies to the recent seasons too: about 40% of the gain there came
  from La Liga 2020/21 (also Barcelona), while in the Bundesliga 2023/24 and Ligue 1 2022/23 it got slightly worse.
- For reference: against StatsBomb xG on the holdouts the site's network is level, −0.0042 [−0.0110; +0.0020] in
  La Liga 2017–2020 and −0.0013 [−0.0059; +0.0028] in the recent seasons.

## Post-shot xG and goalkeepers

`src/psxg.py`. PSxG is the probability of a goal after a shot on target, once it is known where the ball is going.
It is a CatBoost model on shots on target from the 2015/16 leagues without penalties: the pre-shot xG features plus
the point in the goal, but without the goalkeeper's position, because choosing a position counts towards the
goalkeeper. So the only positional feature left is the number of defenders between the ball and the goal. For the
leagues themselves the PSxG and pre-shot xG predictions are out-of-fold (5 folds by match); for tournaments the
models are trained on all leagues. For a save StatsBomb records the point where the goalkeeper took the ball, so the
horizontal position is extended in a straight line to the goal line, and the height is used as recorded.

| Shots on target | Shots | Goals / total PSxG | PSxG: log loss / ROC-AUC | Pre-shot xG: log loss / ROC-AUC |
|---|---|---|---|---|
| Leagues 2015/16, out-of-fold | 12,394 | 3569 / 3574 | 0.390 / 0.875 | 0.586 / 0.779 |
| Men's tournaments | 1864 | 533 / 547 | 0.385 / 0.882 | 0.600 / 0.763 |
| Women's tournaments | 784 | 231 / 244 | 0.419 / 0.856 | 0.622 / 0.766 |
| World Cup 2018 | 461 | 135 / 153 | 0.452 / 0.839 | 0.617 / 0.764 |
| Women's World Cup 2019, Women's Euro 2022 | 684 | 203 / 227 | 0.403 / 0.876 | 0.570 / 0.805 |

- The first version gave a ROC-AUC of 0.97. The reason was a leak through number format: goals lie on the 0.1-yard
  annotation grid, while the extended saves got extra decimals, and the model recognised the outcome from them. After
  rounding the point to 0.1 yard, ROC-AUC is 0.88.
- Saves made far from goal sometimes end up outside the post once extended (1.4% of saves in the leagues), goals
  almost never do. The model gives them a PSxG of about zero, and the goalkeeper gets no credit for such saves.
- At the World Cup 2018 the shot point was annotated the old way: 18% of saves are recorded on the goal line, and 11%
  of goals are not. PSxG is clearly worse there, so the World Cup 2018 is left out of the ranking.

The ranking: goals prevented = total PSxG of shots on target − goals conceded. The band ±1.96·√Σp(1−p) is the spread
an average goalkeeper would show on the same shots by chance alone; it does not include the model's own error.

| Ranking | Goalkeepers | Outside the band | Expected by chance |
|---|---|---|---|
| Leagues 2015/16, from 40 shots on target | 102 | 7: five above (Handanovič +10.8 ± 7.8, Navas +9.0 ± 7.6, Mirante, Bravo, Domenech, the last three right at the edge), two from Ligue 1 below | 5.1 |
| Men's national teams 2021–2024, from 15 shots | 60 | 1 | 3.0 |
| Women's national teams 2019–2025, from 15 shots | 52 | 6 | 2.6 |

- Even a full season (100–150 shots on target) does not separate most goalkeepers from average: the number outside
  the band is close to what chance would give. The leaders are plausible (Handanovič, Navas, Bravo, Oblak, De Gea),
  but their places are mostly within the noise.
- On women's tournaments the model, trained on men's leagues, overstates total PSxG by 8% (434 goals against 471), so
  the surplus of goalkeepers outside the band is largely the model's shift. They are best compared with each other.

### Skill or luck

Each player's matches in the 2015/16 leagues are split into two random halves (200 splits). Chance in different
matches is independent, so the covariance of a player's summed residuals between the halves comes only from the
constant part, skill: E[e_A·e_B] = τ²·n_A·n_B. The rest of the variance per shot, σ², is chance; it is computed from
match totals, because shots within one match are related. The share of skill in a ranking over n shots is
n·τ² / (n·τ² + σ²). The league average is subtracted; the subtraction itself links the league's shots with a
covariance of −σ²/N, which is added back to the estimate. The interval is a bootstrap over players. The method is
checked on xG per shot: the positions a player shoots from are clearly persistent, and the method sees that. The test
on a simulation with a known answer is in `tests/test_stats.py`.

| Shot residual | Share of skill over a season | Skill is half the ranking from | 95% interval |
|---|---|---|---|
| Goalkeeper: PSxG − goals, shots on target | 9% over 111 shots | ≈1100 shots | 320 – ∞ |
| Shooter: goals − xG | 12% over 98 shots | ≈750 shots | 240 – ∞ |
| Shooter: PSxG − xG, shot execution | 24% over 98 shots | ≈320 shots | 160 – 7000 |
| Shooter: xG per shot, method check | 91% over 98 shots | 10 shots | 8 – 12 |

A season is the median for a first-choice goalkeeper (from 40 shots on target) and for the 50 players who shoot most.

- For a goalkeeper ranking to be at least half skill takes about 10 seasons, and one season of data does not rule out
  zero skill. Goalkeepers above the band have more likely had a good season than proven their class.
- Shot execution (PSxG − xG) is the most persistent, but it is borderline too: with a different split into prediction
  folds the lower end of the interval reached zero.
- The team in front of a goalkeeper and a shooter's teammates stay the same within a season, and their influence also
  ends up in "skill". This is an upper bound on personal ability.

![The Goalkeepers section: Serie A and La Liga 2015/16 rankings and the shots against a chosen goalkeeper](docs/keepers-en.gif)

## The xG Lab simulator

`web/` is a Vite and TypeScript site with four sections, in English and Russian (a link in the header or `?lang=ru`). "Shot": players can be dragged, and xG is recomputed right in
the browser by the attention network over raw positions with mirroring (variant C, the average of 3 seeds with
temperature); the shot can be played out. Below the pitch is the goal in perspective from the shot position; the
figures' height and poses are illustrative, as the data only has points on the pitch. The danger map is the shooter's
xG in every 2×2 yard cell with the same line-up: 720 cells with two network passes each (the shot and its mirror
image) in ~1 s, split across frames, so the map spreads as a wave from the goal and does not block dragging.
"Match": real matches from the test tournaments, with a shot map, cumulative xG, the game minute by minute and 10,000
replays from the xG of the shots.
"Goalkeepers": a ranking by post-shot xG and the shots against a goalkeeper on a diagram of the goal.
"Model": how the network is built and its test quality. The TypeScript forward pass matches PyTorch on every shot of
the Copa América 2024 to within 1e-6 (`web/tests`).

```bash
cd web && npm install
npm run dev     # local server
npm test        # match with PyTorch and a check of the replays
npm run build   # static site in web/dist; CI deploys it to GitHub Pages on a push to main
npx playwright install chromium && npm run e2e   # browser tests of every section: desktop and phone
```

CI on every push: ruff and pytest, TypeScript tests, the build and Playwright browser tests; the site is deployed only
if everything passes.

## Women's club seasons in training

Nine StatsBomb Open Data seasons (sample `train_women`): WSL 2018/19–2020/21 and 2023/24, Frauen-Bundesliga, Liga F
and Serie A Women 2023/24, NWSL 2018 and 2023: 1132 matches, 29,302 shots without penalties, 3132 goals (10.7%).
The test tournaments are the same as above. Variant A is trained on the 2015/16 leagues, B on the same leagues plus
women's clubs, and C is the networks from A fine-tuned on women's clubs.
A "women's football" feature was checked on validation within training (15% of matches): log loss 0.2694 with it
against 0.2691 without, so B does not use it.

| Model | Men: log loss A → B | B − A, 95% bootstrap | Women: log loss A → B | B − A, 95% bootstrap |
|---|---|---|---|---|
| Logistic regression | 0.2510 → 0.2511 | +0.0001 [−0.0009; +0.0010] | 0.2562 → 0.2551 | −0.0011 [−0.0024; +0.0001] |
| CatBoost | 0.2462 → 0.2460 | −0.0002 [−0.0022; +0.0019] | 0.2553 → 0.2510 | **−0.0043 [−0.0071; −0.0017]** |
| Attention | 0.2454 → 0.2447 | −0.0007 [−0.0031; +0.0015] | 0.2494 → 0.2501 | +0.0007 [−0.0026; +0.0041] |
| StatsBomb xG | 0.2461 | | 0.2534 | |

- Women's clubs significantly improved CatBoost on women's tournaments, and it became better than StatsBomb xG by log
  loss (0.2510 against 0.2534). On men's tournaments no model changed.
- The attention network gained nothing from the new data: it already transferred to women's football best of all. With
  the added data CatBoost almost caught up with it (0.2510 against 0.2501), so attention's earlier advantage on
  women's football was apparently about transfer from men's data.
- The price is calibration for men: women's clubs score more, and without a separate feature total xG on men's
  tournaments grows: CatBoost 552 → 570, attention 582 → 613, with 533 goals.
- The 2023/24 club seasons were played after the 2023 Women's World Cup: no outcomes leak, but part of the training
  data is later than the test. Women's Euro 2025 was played after all the seasons in B. There (31 matches) CatBoost
  improves just as much: B − A −0.0042 [−0.0088; −0.0000], against −0.0043 [−0.0077; −0.0011] at the 2023 Women's
  World Cup. Attention at Euro 2025 is worse with women's clubs: +0.0065 [+0.0015; +0.0117]. This result was not what
  the check was for, and there are six comparisons by tournament, so it should be rechecked.
- Variant C is fine-tuning: three attention networks from A were fine-tuned on women's clubs only, with a step of 1e-4
  (10 times smaller) and early stopping on 15% of their matches; the parameters were chosen before the run. The
  hypothesis "fine-tuning beats mixing" was not confirmed: on women's tournaments C − A is −0.0004 [−0.0044; +0.0039]
  and C − B −0.0011 [−0.0037; +0.0014]. Men's tournaments did not suffer: C − A −0.0001 [−0.0026; +0.0023]. By
  tournament C repeats the picture of B: −0.0047 [−0.0097; +0.0001] at the 2023 Women's World Cup, +0.0077 [+0.0005;
  +0.0157] at Euro 2025. Both variants were trained on the same clubs, so this is not independent confirmation, and
  the reason for the difference is unclear.

## Licence

The code is under [MIT](LICENSE). The data belongs to StatsBomb and is distributed under the terms of
[StatsBomb Open Data](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
