# F1 Race Lens

An interactive dashboard that shows how F1 laps and races were won. Pick a race and two drivers.

**[Open the live dashboard](https://georgekaippanattu.github.io/f1-race-lens/)**

![Dashboard](docs/screenshot.png)

- **Qualifying lap:** speed traces, the time gap around the lap, and which corners decided it.
- **Race:** the gap between two cars on every lap, lap times, and everyone's tyre strategy.
- **Replay:** both cars drive the lap again, using the speed, throttle, brake and gear that the cars recorded. Pick any lap of any race, or the 2021 Abu Dhabi title decider.
- **Tyre wear:** a statistical estimate of how much time each tyre loses per lap, with its uncertainty.

![Replay of the 2021 Abu Dhabi title decider](docs/replay.png)

It covers every race of the season. For 2026, I checked it against a [separate results dataset](https://github.com/toUpperCase78/formula1-datasets): all 23 race winners and pole times matched.

## Run it

```
pip install -r requirements.txt
python -m racelens                               # newest season, about 1 minute
python -m racelens --year 2025 --only Monaco     # one race
python -m pytest
```

Or with Docker: `docker build -t race-lens . && docker run -p 8080:80 race-lens`, then open http://localhost:8080.

## How the tyre model works

```
lap time = driver + tyre type + wear x tyre age + trend x lap number
```

Old tyres make a car slower, while burning fuel makes it faster, so the two effects hide each other. They can be separated because drivers stop on different laps. Only clean laps are used: no pit stops, yellow flags or first laps.

Laps in the same stint are related, so the uncertainty is clustered by stint. The model is tested on whole stints it hasn't seen, averaged over 20 random splits. For 2026:

- It beats each driver's average lap time in all 23 races. That's an easy test, because every car speeds up as it burns fuel.
- It beats the same model **without tyre age** in 17 of 23. That's the fair test of whether tyre age matters.

In the other six (Miami, Monaco, Italy, Spain, Azerbaijan and São Paulo) the dashboard says there is no reliable estimate.

## Decisions worth explaining

- **Lining up two laps.** Distance is calculated from speed, so it drifts by a few metres. Laps are compared by share of lap completed and scaled to the official time.
- **Merging close corners.** That small misalignment made chicanes show a big gain in one corner and an equal loss in the next. Corners under 150 m apart are now one section.
- **A test with a known answer.** The tyre model is checked on made-up races where the true wear is known.
- **Race laps load on demand.** A season has about 30,000 laps of car data, far too much for one page. Qualifying laps are built in, and race laps are fetched when you open them.
- **The real gap in a replay.** Each car's data starts at zero on every lap. The replay lines the two up with the race clock, so an overtake happens where it really did. As a check, the 2021 decider ends with Verstappen about 2.3 seconds ahead, as it did on the day.
- **A harder baseline.** The first version only compared against driver averages and claimed tyre wear in Monaco, Italy and Spain that the fair test doesn't support. Those claims are gone.

## Limits

- The cars record their position a few times a second. The replay fills in the rest, so a car's exact place across the track isn't reliable.
- Some laps were recorded without a position. Those cars are placed on the track map by how far round the lap they are.
- Traffic isn't modelled, so a car stuck behind another can look like tyre wear.
- Negative wear, as in Las Vegas, usually means the track improved faster than the tyres wore out.
- The finishing order is the order cars crossed the line, before time penalties.

## Put it online

The workflow in `.github/workflows/update.yml` runs the tests, rebuilds the page and publishes it for free on GitHub Pages every Monday.

1. In the repository, go to **Settings > Pages** and set **Source** to **GitHub Actions**.
2. Go to **Actions > Test and publish > Run workflow**.

New races are added by themselves, and a new season takes over after its first race. GitHub pauses scheduled runs in a public repository after 60 days without activity, so after the winter break check the **Actions** tab and turn the workflow back on if needed.

## Data and credits

[TracingInsights](https://github.com/TracingInsights) (Apache 2.0), extracted with [FastF1](https://github.com/theOehrly/Fast-F1). Unofficial and not associated with Formula 1.
