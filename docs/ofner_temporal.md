# Temporal command filtering on Ofner imagery replay

The rest-aligned primer uses the fixed 8–30 Hz parent and 15–25 Hz
imagery child. The five held-person folds fit on four source participants
and align the target with six labeled REST windows in run 1. The cue
reference reproduces the prior +1 to +3 s predictions on runs 2–10.

Replay filters each full recording causally and estimates both class
scores on two-second trailing windows every 250 ms. The evaluation uses
cue labels to define scoring intervals. The replay uses sample time to
schedule windows, and the command filter carries its state through cues,
gaps and other tasks, resetting at each recording boundary.
[Ofner trial timing](https://doi.org/10.1371/journal.pone.0182578)

The seven predefined policies in `configs/ofner_temporal.json` compare
the raw gate, a child margin check, 2-of-3 voting, EMA with hysteresis, and
three variants using EMA with voting. Voting requires the same direction
to reach 0.60 child confidence and meet the macro enter threshold in at
least K of the last N ticks. Holds occupy history slots. EMA smooths the
joint scores P(MOVEMENT) × P(OPEN or CLOSE | MOVEMENT) with weight 0.55
on the latest tick. The two smoothed scores sum to smoothed movement
confidence. Their ratio gives the conditional subtype confidence.

The standard EMA policies enter at 0.65 macro and 0.60 subtype
confidence, and retain at 0.55 macro and 0.55 subtype confidence. An
additional 2-of-3 policy tests 0.60 macro enter and 0.50 macro exit.
In the combined policies, K-of-N confirmation is required at entry,
while the exit thresholds determine retention. A current raw margin
below 0.10 forces HOLD, even while a command is active. A direction
change releases the EMA command before it can enter the other direction.
The LDA scores are uncalibrated.

Results distinguish ticks ending anywhere within a labeled trial from
windows fully contained within one. The report also counts entire
movement trials with no command and REST trials with any false command.
Wrong subtype rates use all true movement ticks and also forwarded true
movement ticks. Overlapping windows are correlated. The source cohort
previously informed the decoder, so the results are exploratory.

Run from the project root with the existing Ofner data, child sweep
predictions and Python environment.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_temporal --output outputs/ofner2017_temporal
```

Use a fresh output directory for repeats. The output stores the
protocol, pooled and per-person metrics, continuous scores, commands and
a Markdown report. The command filter accepts a score stream one
window at a time.

## Results on the development cohort

The cue-window reference reproduced 61.9% movement held and 14.1% false
REST activation. The replay covered 45 recordings and 242.4 minutes.
Among 3,263 fully contained windows, the raw overlap gate held 65.7%
of movement and falsely activated on 17.1% of REST.

The standard EMA policy with 2-of-3 confirmation held 80.3% of movement
and reduced REST false activation to 13.0%. Wrong OPEN/CLOSE per true
movement tick fell from 15.5% to 9.2%, while the error rate among emitted
true movements rose from 45.1% to 47.0%. Command transitions across the
continuous recordings fell from 26.5 to 12.9 per minute.

No temporal policy brought the per-window hold rate below the 61.9%
cue reference or the 65.7% matched overlap baseline. At the trial level,
EMA with 2-of-3 confirmation increased the fraction of movement trials
with zero commands from 39.6% to 61.3%, and reduced the fraction of REST
trials with any command from 51.1% to 35.9%. These trial-level rates count
the entire cue interval. The fully contained window rates use only ticks
whose trailing window lies entirely inside a labeled interval.
