# Learn LineGuard in one sitting

1. **Inspect the sample scatter.** Most points follow one line, while some have large upward offsets. Compare what fitting every squared error does with fitting a selected consensus.
2. **Read `fit`.** Both estimators receive exactly the same one-dimensional pixel array and observed mm targets. No simulator truth or corruption flags are accepted by the schema. The tests spy on RANSAC's actual fit call to verify that boundary.
3. **Understand RANSAC.** A small random subset proposes a line. Other points support it if their absolute residual is within the threshold. A large consensus can protect against some severe errors, but cannot identify measurement truth.
4. **Inspect the final refit.** The selected line is fitted again using consensus points. The test independently fits ordinary least squares on those points and checks the resulting parameters. This explains why the saved consensus mask need not equal a new threshold test after refitting.
5. **Try the custom CSV.** Change a target by a large amount and watch the lines respond. Custom results are not independently evaluated. Do not describe the sample's test MAE as the accuracy of your custom fit.
6. **Explain clean-test evaluation.** The training set has contamination; the held-out test does not. That protocol asks whether the estimator recovers the underlying clean relationship. It is different from detecting future corruption or performing well on every observed target.

## Internship discussion prompts

- Why can least squares move toward an extreme point? Squared error gives a large residual a large contribution to the objective.
- What does the threshold mean? A target-space residual tolerance in mm for this model; it is not a learned probability.
- Why two sampled points? A line with one feature and an intercept can be determined from two distinct coordinates. Degenerate sampled coordinates and misleading consensus remain possible.
- What does stop_probability=0.99 mean? A sampling-stop setting based on an estimated inlier fraction, not a 99% guarantee that a prediction is right.
- Why keep outlier flags separate? Feeding them into training would give the estimator information unavailable when facing real unknown errors.
- What is the main limitation? This simulation uses a single line and large offsets; real calibration can violate both assumptions.

## Small extensions

Reserve development data before changing the threshold. Add smaller offsets, leverage points or a curved relationship and document failure cases. Compare another robust estimator such as Huber regression on a fresh final test set. These are suggested exercises, not implemented results.
