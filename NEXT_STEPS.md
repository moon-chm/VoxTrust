# VoxTrust: what to do after training

Follow the parts in order. All commands are for PowerShell.

Times marked "estimate" have not been measured with your model.

| Part | What you get | Time |
|---|---|---|
| A | Confirm the first model finished | 5 minutes |
| B | Trial run on validation patients | about 40 minutes (estimate) |
| C | Real results on test patients | about 5 hours (estimate) |
| D | See and question the results | 15 minutes |
| E | Four more models | about 2 days |
| F | Five-model results and uncertainty | about 1 day (estimate) |
| F2 | A "do not trust" threshold | a few hours (estimate) |
| G | Notes on using single scans | read only |
| H | Report | your choice |

## Before every part

1. Plug in the charger.
2. Stop Windows from sleeping: Settings > System > Power > Screen and sleep > "When plugged in, put my device to sleep after" > Never.
3. If you close the lid: Control Panel > Power Options > Choose what closing the lid does > Plugged in > Do nothing.
4. Put the laptop on a hard, flat surface with the vents clear.
5. Open PowerShell and go to the project:

   ```powershell
   cd E:\VoxTrust
   ```

6. Run only one heavy job at a time (training or benchmark). Both need the whole graphics card.
7. Close games and other programs that use the graphics card.

## Part A. Confirm the first model finished

1. Check the status:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 status
   ```

2. Read the `State:` line.

   | You see | Meaning | Do this |
   |---|---|---|
   | `running` | Not finished, or doing its final check after round 250 | Wait |
   | `PAUSED` | You paused it | Run the command with `resume` instead of `status` |
   | `not running` and `Training has finished.` | Done | Go to step 3 |
   | `not running` without that line | Stopped by a restart or an error | Run `resume`, then see "If something goes wrong" |

3. Confirm the model file exists. This must print `True`:

   ```powershell
   Test-Path models\nnunet\Dataset501_VoxTrust\nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres\fold_0\checkpoint_final.safetensors
   ```

4. Look at the validation score:

   ```powershell
   Select-String "Mean Validation Dice" models\train_fold0.log
   ```

   This is the average overlap on validation patients. It is not your final accuracy.

5. Back up the model. Copy the folder `E:\VoxTrust\models` to a second drive if you have one.

## Part B. Trial run on validation patients

This runs the whole evaluation on 22 validation patients. It finds problems before you touch the test patients, and shows how fast your laptop is.

1. Start it:

   ```powershell
   .venv\Scripts\voxtrust benchmark data\OpenDataset --sets validation --db outputs\validation.sqlite
   ```

2. Each line shows `patient number / total`, the patient and the heart phase (ED = relaxed, ES = squeezed).
3. Time the first five patients. Multiply by 4.4 for this run, and by 33 for Part C.
4. To stop it, press Ctrl+C. To continue, run the same command again. Finished work is skipped.
5. When it ends, it prints `0 not evaluated`. If the number is higher, read the `not evaluated:` lines above it.
6. Make the summary:

   ```powershell
   .venv\Scripts\voxtrust report --db outputs\validation.sqlite --out outputs\validation_summary.csv
   ```

7. Open `outputs\validation_summary.csv` in Excel. Filter `degradation` to `clean`.
8. Check `dice_mean` for the three structures. It should be close to the score from Part A step 4. If it is far lower (for example 0.4), stop and ask Claude. Do not continue.

## Part C. Real results on test patients

Rule: after you see these results, do not change the model or any setting to improve them. If you do, they stop being a fair test.

1. Decide now which Dice score counts as a failure. The current choice is 0.7. Write it down.
2. Start the benchmark (44 patients from scanner makers used in training, 122 from makers not used):

   ```powershell
   .venv\Scripts\voxtrust benchmark data\OpenDataset
   ```

3. Leave it running. If the laptop restarts, run the same command again.
4. Check for `0 not evaluated` at the end. Note down any patient that was not evaluated.
5. Make the summary:

   ```powershell
   .venv\Scripts\voxtrust report
   ```

   This writes `outputs\summary.csv`.

6. Back up `outputs\results.sqlite` and `outputs\summary.csv`.

## Part D. See and question the results

1. Start the app on a new port (8137 is the one showing sample data):

   ```powershell
   .venv\Scripts\voxtrust serve --port 8138
   ```

2. Open http://127.0.0.1:8138 in Chrome.
3. Open **Results**. The orange "Made-up sample data" bar must not appear.
4. For each of the three structures, note:
   - the score at level 0 (original scans),
   - the most harmful damage in the table at level 3,
   - the gap between the solid and dashed lines (training makers against other makers).
5. Switch "Unseen scanner maker" to C, then D, and note which is worse.
6. Open **Ask** and try: "Which damage hurts the right ventricle most at level 3 on unseen scanners?"
7. Compare the numbers in the answer with the Results table. If there is a "Check this answer" warning, do not use that answer.
8. To stop the app, press Ctrl+C.

## Part E. Four more models

Skip this and Part F if one model is enough for you. You then have no uncertainty result.

1. Make sure no benchmark is running.
2. Start model 2 (`-Fold 1`):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 resume -Fold 1
   ```

3. Check it:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\train.ps1 status -Fold 1
   ```

4. Wait for `Training has finished.` and `State: not running` (about 12 hours).
5. Repeat steps 2 to 4 with `-Fold 2`, then `-Fold 3`, then `-Fold 4`. Never start two together.
6. Pause, resume and stop work the same way. Always include the `-Fold` number.

## Part F. Five-model results and uncertainty

1. Trial on validation first:

   ```powershell
   .venv\Scripts\voxtrust benchmark data\OpenDataset --folds 0 1 2 3 4 --sets validation --db outputs\validation.sqlite
   ```

2. If it reports `0 not evaluated`, run the test patients:

   ```powershell
   .venv\Scripts\voxtrust benchmark data\OpenDataset --folds 0 1 2 3 4
   ```

3. Make both reports, using the failure value from Part C step 1:

   ```powershell
   .venv\Scripts\voxtrust report
   .venv\Scripts\voxtrust uncertainty --failed-below 0.7
   ```

4. Open `outputs\uncertainty.csv` and read these columns:

   | Column | Meaning |
   |---|---|
   | `agreement_auroc` | How well disagreement finds bad outlines. 0.5 is guessing, 1.0 is perfect |
   | `agreement_auroc_low`, `_high` | 95% interval. If `low` is under 0.5, it may be no better than guessing |
   | `rules_auroc` | The same score for the simple checks |
   | `failures_caught_by_rules`, `_by_agreement` | Failures found when both reject the same number of cases |
   | `error_rejecting_10pct` | Error left after setting aside the 10% least trusted |

5. Report the `clean only` rows as well as the `all versions` rows.
6. Restart the app (Part D). The Results page now lets you choose between one model and five.

## Part F2. Trust threshold

Do this after Part F step 2. It uses the 22 calibration patients.

1. Benchmark the calibration patients with all five models:

   ```powershell
   .venv\Scripts\voxtrust benchmark data\OpenDataset --folds 0 1 2 3 4 --sets calibration --db outputs\calibration.sqlite
   ```

2. Decide before the next step how many failures you accept among trusted outlines. The current choice is 5%.
3. Choose the thresholds (one per structure). This works once; it will not overwrite `outputs\thresholds.json`:

   ```powershell
   .venv\Scripts\voxtrust calibrate --failed-below 0.7 --max-failures 0.05
   ```

4. Read the printout. `trusted_share` is how often the system would trust an outline. `"threshold": null` means no value met your limit.
5. See how they hold on the test patients:

   ```powershell
   .venv\Scripts\voxtrust check-threshold
   ```

   Compare `failure_share_among_trusted` with your 5%. If it is higher on unseen scanner makers, report that. Do not change the threshold to hide it.
6. To use them on one scan (replace `scan.nii.gz` with a real file, and the frame with the one you want):

   ```powershell
   .venv\Scripts\voxtrust run scan.nii.gz --frame 0 --units mm --out outputs\case01 --folds 0 1 2 3 4 --thresholds outputs\thresholds.json
   ```

## Part G. Notes on using single scans


Nothing in this list is left to build. For M&Ms scans with `run` or `check`, add `--units mm`
(the benchmark already does). The viewer shows the disagreement map for any run made with
`--folds 0 1 2 3 4`.

The unfamiliar-image check is built. `voxtrust run` uses `outputs\familiar.json` if it is there;
`.venv\Scripts\voxtrust fit-familiar` recreates it from the training and validation scans.

## Part H. Report

Suggested sections:

1. Problem: a segmentation can be wrong without any sign.
2. Data: M&Ms, four scanner makers. Excluded patients and why (see `data\split.csv` and the README).
3. Method: split, model, 250 rounds, eight kinds of damage at five levels, measures.
4. Results: from `outputs\summary.csv`, with patient counts and intervals.
5. Uncertainty: from `outputs\uncertainty.csv`.
6. Limits: research only; damage is simulated and its levels are not matched to real scans; one dataset; heart MRI only; trained 250 rounds, not 1000.
7. Credit the M&Ms dataset and nnU-Net as their authors ask. M&Ms is for research use; ask the organisers before any other use.

## If something goes wrong

| Problem | What to do |
|---|---|
| Training is `not running` before round 250 | `train.ps1 resume`. It continues from the last save (every 50 rounds) |
| It stops again | `Get-Content models\train_fold0.err.log -Tail 30` and send that to Claude |
| `CUDA out of memory` | Close other graphics programs, restart the laptop, run the command again |
| `Training has not finished` from benchmark | Part A: the model file is missing |
| `No results at ...` | Run the benchmark first |
| Port already in use | Use another number, for example `--port 8139` |
| Ask shows an error from Groq | Check the key in `.env`; a 429 error means wait a minute |
| Disk is full | Free space, then run the same command again |

## Do not

- Delete or recreate `data\split.csv`.
- Run preprocessing again while training.
- Share `.env`, the M&Ms data or its download link.
- Use these results for any medical decision.
