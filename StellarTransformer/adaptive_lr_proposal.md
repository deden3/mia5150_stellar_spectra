# Combined proposal: Optional adaptive learning rates across StellarTransformer

Status: proposal only. No training-code changes or experiments are authorized by
this document.

This specification combines the supplied proposal's validation-driven scheduler,
explicit logging, configuration, checkpoint compatibility, and verification with
four additions:

1. Support all StellarTransformer training modes.
2. Resolve minimum rates independently for each optimizer group.
3. Record both the rate used during an epoch and the rate selected for the next.
4. Configure the improvement threshold explicitly, defaulting to the MLP's zero
   threshold.

The decisions below form one implementation specification; they are not alternative
plans requiring additional choices.

## Objective

Add optional PyTorch `ReduceLROnPlateau` scheduling to every StellarTransformer
training mode. Enable it with `--lr-scheduler plateau`. If the argument is absent,
or explicitly set to `none`, preserve existing behavior.

When scheduling is enabled, append `_alr` to the experiment prefix before the
timestamp so adaptive runs are identifiable in output directories and TensorBoard.

## 1. Scope

The future implementation should modify only these training scripts, plus relevant
existing tests or documentation:

| Script | Training mode | Scheduler metric |
| --- | --- | --- |
| `train_spectrum_autoencoder.py` | Autoencoder reconstruction | Validation reconstruction MSE |
| `train_stellar_regression_head.py` | Frozen encoder, trainable regression head | Combined standardized validation MSE |
| `train_stellar_regression_head.py --fine-tune` | Joint encoder and head fine-tuning | Combined standardized validation MSE |
| `train_stellar_streg.py` | Supervised Transformer, including shared head, three heads, and three CLS tokens | Combined standardized validation MSE |

Reuse small helper functions in `train_spectrum_autoencoder.py`, which already
provides shared utilities to the other training scripts. No new training script or
configuration framework is needed.

`evaluate_spectrum_representation.py` performs evaluation rather than training and
needs no scheduler. Do not change `Proposal_Code/`, `Frozen LLM/`, historical runs,
or existing checkpoints.

## 2. Command-line interface

Expose the same options in all three training entry points:

| Argument | Default | Meaning |
| --- | --- | --- |
| `--lr-scheduler {none,plateau}` | `none` | Enable scheduling only with `plateau` |
| `--lr-factor FLOAT` | `0.5` | Multiply each group's learning rate by this factor on a plateau |
| `--lr-patience INT` | `5` | Allowed consecutive non-improving validation epochs before a reduction |
| `--min-lr-ratio FLOAT` | `0.01` | Minimum rate as a fraction of each group's initial rate |
| `--lr-threshold FLOAT` | `0.0` | Relative improvement threshold; zero matches the current MLP scheduler |

Existing `--learning-rate`, `--encoder-learning-rate`, `--patience`, and every
other current option retain their meanings and defaults. Scheduler tuning options
take effect only when `--lr-scheduler plateau` is selected.

Use `--lr-scheduler plateau` as the single enabling interface, in place of the
attachment's `--adaptive-lr`. Do not add a second enabling flag or precedence
rules. Retain the ratio-based floor instead of the attachment's absolute
`--min-lr`: it generalizes to separate fine-tuning groups and gives the same
`1e-6` minimum for the default supervised rate of `1e-4`.

For example, the shared argument definitions would include:

```python
parser.add_argument('--lr-scheduler', choices=['none', 'plateau'], default='none')
parser.add_argument('--lr-factor', type=float, default=0.5)
parser.add_argument('--lr-patience', type=int, default=5)
parser.add_argument('--min-lr-ratio', type=float, default=0.01)
parser.add_argument('--lr-threshold', type=float, default=0.0)
```

Provide descriptive help for each argument in the implementation.

For enabled scheduling, validate settings before data loading or output creation:

- `lr_factor` is finite and strictly between zero and one.
- `lr_patience` is a nonnegative integer.
- `min_lr_ratio` is finite and satisfies `0 < min_lr_ratio <= 1`.
- `lr_threshold` is finite and nonnegative.
- Resolved minimum rates are finite, positive, and no larger than their initial
  rates.

Retain existing validation of the initial learning rates.

## 3. Preserve behavior when scheduling is disabled

With no scheduler argument, or with `--lr-scheduler none`:

- Construct no scheduler and make no scheduler calls.
- Keep optimizer rates constant, as they are today.
- Keep all existing prefixes, paths, and timestamp handling.
- Preserve the existing training, validation, checkpoint-selection, early-stopping,
  AMP, and gradient-clipping paths.
- Preserve existing history columns, TensorBoard tags, console messages, and
  configuration/checkpoint metadata; add scheduler-specific output only for
  enabled scheduling. In particular, do not let new parser defaults introduce
  scheduler fields through the supervised script's `vars(args)` serialization.
- Consume no additional random numbers or training batches.

New options in `--help` are expected. Normal fixed-rate invocations must continue
to behave as before.

## 4. Scheduler configuration and minimum rates

Create the scheduler after the existing AdamW optimizer is fully constructed:

```python
scheduler = None
if args.lr_scheduler == 'plateau':
    initial_learning_rates = [group['lr'] for group in optimizer.param_groups]
    minimum_learning_rates = [
        rate * args.min_lr_ratio for rate in initial_learning_rates
    ]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.lr_factor,
        patience=args.lr_patience,
        threshold=args.lr_threshold,
        threshold_mode='rel',
        cooldown=0,
        min_lr=minimum_learning_rates,
    )
```

Keep AdamW, its starting rates, parameter groups, and weight decay unchanged.
Capture each group's initial rate once and calculate its minimum from that rate,
not from its rate after a reduction. For fine-tuning, preserve the existing group
order: encoder first, head second.

With current defaults and a ratio of `0.01`:

| Training mode / optimizer group | Initial rate | Minimum rate |
| --- | ---: | ---: |
| Autoencoder | `1e-4` | `1e-6` |
| Supervised Transformer | `1e-4` | `1e-6` |
| Frozen regression head | `1e-3` | `1e-5` |
| Fine-tuning encoder | `1e-5` | `1e-7` |
| Fine-tuning head | `1e-3` | `1e-5` |

One scheduler should control both fine-tuning groups. Reduce both groups by the
same factor, subject to their proportional floors and the scheduler's numerical
tolerance. Using a single absolute floor of `1e-5` would prevent the default
fine-tuning encoder rate from decreasing.

These are proposed starting settings for experiments, not confirmed optimal
hyperparameters.

Set `threshold=0.0` explicitly rather than relying on PyTorch's nonzero default.
This matches the MLP's plateau detection and the existing strict decrease used for
checkpoint selection. A positive `--lr-threshold` deliberately requires a larger
relative improvement for the scheduler only; it must not alter checkpoint
selection or early stopping.

## 5. Epoch integration and early stopping

For each epoch with scheduling enabled:

1. Capture the rate of each optimizer group before training. These are the rates
   used during this epoch.
2. Run the existing training and validation code.
3. Check that validation loss is finite.
4. Apply the existing best-checkpoint selection and non-improvement counting. On
   improvement, copy this epoch's used rates into `best_epoch_learning_rates` and
   save them with that best checkpoint before stepping the scheduler.
5. Call `scheduler.step(validation_loss)` exactly once after validation.
6. Record rates used and rates selected for the next epoch. Print any reductions.
7. Apply the existing early-stopping condition.

The scheduler update must remain guarded:

```python
if scheduler is not None:
    scheduler.step(validation_loss)
```

Capture `learning_rate` before that call, not from the already-reduced optimizer
rate when writing the completed epoch's CSV row or TensorBoard value. Capture
`next_learning_rate` after the call. For fine-tuning, perform the same operation
for both groups.

Use validation loss only. Test metrics, MLP baseline metrics, and individual
physical-unit target errors must not control scheduling.

Retain the current AMP handling of skipped optimizer steps. Do not step the
scheduler per batch. An epoch in which all updates fail must retain its existing
failure behavior.

Keep scheduler patience at its proposed default of `5` and early-stopping patience
at its existing default of `10`. For the actual three-CLS experiment and its
matched fixed-rate control, explicitly use `--patience 20`. Do not change the
default automatically and do not reset its counter after a rate reduction.

Increase the maximum epoch budget for the planned experiments to `200`, using
explicit `--epochs 200` in both adaptive and fixed-rate commands. This is an upper
budget, not a requirement to complete all 200 epochs: validation-based early
stopping can end either run earlier. Preserve the existing CLI epoch default of
`100` so commands without the new argument keep their current behavior.

With scheduler patience `5`, the first reduction follows six consecutive
non-improving epochs. The lower rate takes effect during the following epoch.

## 6. Experiment names and output paths

Resolve the existing architecture/custom prefix first, then append `_alr` when
`--lr-scheduler plateau` is active. Append it once; a prefix already ending in
`_alr` should not receive a duplicate suffix.

| Invocation / mode | Resulting prefix before timestamp |
| --- | --- |
| Autoencoder with scheduling | `tfr_aenc_alr` |
| Frozen regression head with scheduling | `tfr_rhead_alr` |
| Fine-tuning with scheduling | `tfr_ftune_alr` |
| Supervised shared head with scheduling | `tfr_streg_alr` |
| Supervised `--3MLPs` with scheduling | `tfr_streg_3heads_alr` |
| Supervised `--3CLSs` with scheduling | `tfr_streg_3cls_3heads_alr` |
| Supervised `--3CLSs --patch-size 20` with scheduling | `tfr_streg_3cls_3heads_p20_alr` |
| Custom `--prefix experiment` with scheduling | `experiment_alr` |

When scheduling is absent or `none`, use the existing resolved prefix unchanged.
The `_alr` suffix represents an enabled scheduler; merely supplying
`--lr-scheduler none` must not add it.

Retain timestamp creation, smoke-run locations, collision handling, and all
checkpoint filenames. An explicit `--output` remains authoritative and must not be
renamed; record scheduling in its configuration instead.

## 7. Logging and saved configuration

For enabled scheduling, extend the existing CSV history with:

- Single group: `learning_rate`, `next_learning_rate`.
- Fine-tuning: `encoder_learning_rate`, `next_encoder_learning_rate`,
  `head_learning_rate`, `next_head_learning_rate`.

The unsuffixed rate is the rate used during the completed epoch; the `next_` rate
is the rate after the scheduler step, even if early stopping ends training there.

Use the existing TensorBoard writer and existing learning-rate tags where present.
For active runs, consistently log:

- Single group: `learning_rate` and `next_learning_rate`.
- Fine-tuning: `learning_rate/encoder`, `learning_rate/head`,
  `next_learning_rate/encoder`, and `next_learning_rate/head`.

Use `add_scalar`, not `add_scalars` or additional writers that create child runs.
Do not re-enable disabled comparison logging. Keep the current per-target
validation MAE logs and all other output intact.

Print rate reductions clearly, for example:

```text
Epoch 25: learning rate reduced from 0.0001 to 0.00005 for the next epoch.
```

Include group names for fine-tuning messages. Use formatting that shows small
rates accurately, such as `:.6g`.

For active runs, add explicit fields to the existing `config.json` or
`regression_config.json`, following the supplied proposal's readable metadata
approach:

| Field | Value / meaning |
| --- | --- |
| `adaptive_lr` | `true` |
| `lr_scheduler` | `ReduceLROnPlateau` |
| `lr_factor` | Requested reduction factor |
| `lr_patience` | Requested scheduler patience |
| `lr_threshold` | Requested relative threshold |
| `lr_threshold_mode` | `rel` |
| `lr_cooldown` | `0` |
| `min_lr_ratio` | Requested floor ratio |
| `lr_monitor` | `validation_reconstruction_MSE` or `validation_standardized_MSE` |
| `lr_group_names` | `['model']`, `['head']`, or `['encoder', 'head']` |
| `initial_learning_rates` | Initial rates in optimizer group order |
| `minimum_learning_rates` | Resolved absolute floors in optimizer group order |
| `best_epoch_learning_rates` | Rates used during the best validation epoch |
| `last_epoch_learning_rates` | Rates used during the last completed epoch |
| `final_learning_rates` | Optimizer rates after the final scheduler step |

For single-group runs, also record scalar `min_lr`, `initial_learning_rate`, and
`final_learning_rate` for easy inspection, including the supervised experiment
described in the attachment. The scalar `min_lr` is the resolved floor, not a new
CLI argument. For two-group fine-tuning, use the named groups and ordered arrays
to avoid assigning one scalar to two different rates.

Retain existing initial `learning_rate` and `encoder_learning_rate` fields. Save
initial settings before training, and update best/final fields as those epochs
become available. Best-checkpoint metadata describes the selected epoch; the
completed run's configuration describes the whole run. Do not rewrite the best
checkpoint merely to add training-end rates.

Capture the best-checkpoint rates from an independent epoch-start snapshot:

```python
# At the start of each epoch, when scheduling is enabled:
epoch_learning_rates = [float(group['lr']) for group in optimizer.param_groups]

# After validation, inside the existing improvement branch, before torch.save:
best_epoch_learning_rates = epoch_learning_rates.copy()
config['best_epoch_learning_rates'] = best_epoch_learning_rates.copy()
```

Save this metadata with the same epoch and model weights selected by validation.
Do not obtain best-epoch rates by querying the optimizer at the end of training,
and do not replace them with rates chosen for the next epoch. Later reductions or
updates to final-rate metadata must not change the saved best-epoch rates. Apply
the same rule to both fine-tuning groups.

For disabled scheduling, retain the old metadata instead of adding these fields,
even with `adaptive_lr=false`. This prioritizes the user's requirement that an
existing invocation retain its existing output.

## 8. Checkpoints and model restoration

Keep checkpoint format versions, model-state structure, method identifiers, and
model-loading APIs unchanged. Scheduler settings can be recorded through the
existing configuration dictionaries for active runs.

Existing checkpoints must remain loadable without scheduler metadata. Inference
does not require a scheduler, and adding training-resume support is outside this
proposal.

Release the scheduler together with the optimizer before reconstructing the best
model. The scheduler retains an optimizer reference, which could otherwise keep
the previous model and optimizer tensors allocated during restoration.

Do not change model architectures, CLS configurations, patch embeddings,
attention, regression MLP dimensions, initialization, parameter freezing, losses,
splits, target standardization, optimizer settings, baseline MLP results, or
evaluation definitions. With scheduling enabled, the scheduled rates and resulting
training trajectory are the intended changes; model predictions are not expected
to remain identical to a fixed-rate experiment.

## 9. Verification before full experiments

1. **Disabled-path equivalence:** compare no argument and explicit `none` against
   the existing fixed-rate code using a controlled seed and deterministic CPU
   setup. Check rates, updates, checkpoint predictions, early stopping, prefixes,
   metadata, history columns, and TensorBoard tags, allowing only expected
   timestamp/timing differences. Ignore only differences in the chosen isolated
   test output location.
2. **Plateau timing:** use controlled finite validation losses. With patience `5`,
   verify no reduction during five stalled epochs and a reduction after the sixth;
   verify the new rate is used on the following epoch. Also test patience `0`.
3. **Improvement detection:** verify strict decreases reset the scheduler's counter
   with threshold zero, and a positive relative threshold behaves as configured.
4. **Minimum rates:** force repeated reductions and verify rates never fall below
   their resolved floors, including separate fine-tuning groups and custom initial
   rates.
5. **Early stopping:** verify that rate reductions do not reset its counter and
   that the best validation checkpoint is still selected and restored.
   Verify that scheduler patience remains `5` and default early-stopping patience
   remains `10`; the actual comparison explicitly selects `20` for both runs.
6. **Prefix handling:** cover default/custom prefixes, architecture and patch
   suffixes, an existing `_alr` suffix, disabled scheduling, and explicit `--output`.
7. **Integration:** run short isolated checks for autoencoder training, frozen-head
   training, fine-tuning, and supervised one-head, three-head, and three-CLS modes.
   Reuse existing smoke support where available; do not add a new public smoke-test
   interface solely for this work.
8. **Reporting and restoration:** verify CSV and TensorBoard rates match actual
   optimizer values, no child runs are created, expected evaluation outputs exist,
   and existing checkpoint loaders work. A two-epoch smoke run verifies integration;
   controlled scheduler tests must verify the later plateau reduction separately.
9. **CLI validation:** reject nonfinite or out-of-range enabled scheduler settings
   before loading data, and retain all pre-existing command-line arguments.
10. **Best-checkpoint rate capture:** use a controlled sequence in which the best
    validation epoch precedes a later rate reduction and training continues.
    Check that the saved checkpoint's epoch and rates match the best epoch's used
    rates, while final metadata correctly reports the later rates. Verify that
    subsequent config updates cannot overwrite best-epoch metadata.
11. **Matched comparison configuration:** verify the adaptive and fixed-rate
    three-CLS commands use identical training settings, including `--epochs 200`
    and `--patience 20`, with only scheduler controls and output identification
    differing. Confirm `lr_threshold=0.0` in the adaptive configuration.

No full training experiments or historical-output rewrites are required to
implement and verify scheduler integration. Smoke metrics are not experiment
results.

## 10. Proposed usage after implementation

Existing behavior, unchanged:

```powershell
uv run python StellarTransformer/train_stellar_streg.py --3CLSs --patch-size 20
```

Actual three-CLS comparison: fixed learning rate, maximum 200 epochs and explicit
early-stopping patience 20:

```powershell
uv run python StellarTransformer/train_stellar_streg.py --3CLSs --patch-size 20 --d-model 128 --n-heads 4 --batch-size 32 --seed 42 --device cuda --learning-rate 1e-4 --weight-decay 1e-4 --dropout 0.1 --max-grad-norm 1.0 --epochs 200 --patience 20
```

Actual three-CLS comparison: adaptive learning rate with the same training
settings, scheduler patience 5, and threshold 0.0:

```powershell
uv run python StellarTransformer/train_stellar_streg.py --3CLSs --patch-size 20 --d-model 128 --n-heads 4 --batch-size 32 --seed 42 --device cuda --learning-rate 1e-4 --weight-decay 1e-4 --dropout 0.1 --max-grad-norm 1.0 --epochs 200 --patience 20 --lr-scheduler plateau --lr-factor 0.5 --lr-patience 5 --min-lr-ratio 0.01 --lr-threshold 0.0
```

This adaptive command would use a prefix of
`tfr_streg_3cls_3heads_p20_alr` followed by the existing timestamp.

Three-CLS integration smoke test, adapted from the supplied proposal:

```powershell
uv run python StellarTransformer/train_stellar_streg.py --3CLSs --patch-size 20 --d-model 128 --n-heads 4 --batch-size 4 --lr-scheduler plateau --smoke-test
```

Verify training, validation, best-checkpoint restoration, and final evaluation
complete. Check the `_alr` prefix, the scheduler configuration, and both history
rate columns. With default scheduler patience, this short smoke run is not
expected to demonstrate a plateau reduction.

Adaptive autoencoder training:

```powershell
uv run python StellarTransformer/train_spectrum_autoencoder.py --lr-scheduler plateau --epochs 200
```

Adaptive frozen-head training:

```powershell
uv run python StellarTransformer/train_stellar_regression_head.py --lr-scheduler plateau --epochs 200
```

For an existing fine-tuning command, retain its required `--fine-tune`,
`--head-checkpoint`, and encoder checkpoint settings, and append
`--lr-scheduler plateau --epochs 200`. These other-mode examples retain default
early-stopping patience `10`; the explicit `20` above is for the actual three-CLS
comparison.

## 11. Controlled adaptive versus fixed-rate experiment

Use the paired three-CLS commands above to isolate scheduling. Hold all other
training settings constant:

- Same three-CLS/three-head model, patch size, embedding width, head count,
  Transformer layer count, dropout, and trainable parameters.
- Same prepared data, train/validation/test IDs, target scaling, and baseline
  source.
- Same seed, initialization procedure, shuffled-loader setup, batch size, device,
  precision, software environment, and hardware.
- Same AdamW initial learning rate, weight decay, clipping, and other optimizer
  settings.
- Same maximum epoch budget `200`, early-stopping patience `20`, checkpoint
  selection rule, and evaluation definitions.

Only scheduler mode/settings and the generated `_alr` output identification should
differ. Retain separate timestamped directories. If batch size or another shared
setting needs adjustment, adjust both commands before running either comparison.

Compare learning curves, learning-rate history, best validation MSE, best epoch,
epochs completed, elapsed time, and the restored best checkpoints' test metrics.
Different stopping epochs are valid outcomes of the same early-stopping policy;
do not force them to match. Validation controls selection, and test results remain
final reporting rather than a basis for choosing scheduler settings. Any multi-seed
extension should use the same predeclared seeds in matched pairs.

These full experiments are a later evaluation step. Updating or implementing this
proposal does not itself request launching them.

## Acceptance criteria

- Every training mode supports the same optional scheduler arguments.
- No scheduler argument, or explicit `none`, preserves existing behavior.
- Enabled scheduling uses validation MSE and applies reductions once per epoch.
- Default scheduler patience is `5`, default early-stopping patience stays `10`,
  and default `lr_threshold` is `0.0`.
- The actual three-CLS adaptive and fixed-rate experiments explicitly use
  `--patience 20 --epochs 200` with otherwise identical training settings.
- Encoder/head rates and floors are handled correctly during fine-tuning.
- Active runs receive `_alr` in generated prefixes without renaming explicit
  output paths.
- Rate histories, reduction messages, and configuration are reproducible and
  visible inside each existing TensorBoard run.
- Existing architectures, data, losses, early stopping, checkpoint compatibility,
  baseline reporting, and evaluation definitions remain intact.
- Best-checkpoint rates are copied from the selected epoch's used rates before
  the scheduler step and remain distinct from last/final rates.
- Only the requested optional scheduling behavior and its reporting are added.
