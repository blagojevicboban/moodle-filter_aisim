# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2027-01-01

### Added
- Optional Lab Tutor: with the plugin `local_labtutor` installed and switched on, a tutor character beside an exercise gives three levels of hints, never the solution. Without that plugin nothing changes.

## [1.1.1] - 2026-12-30

### Fixed
- The drawings of all 13 simulations now follow the dark and the high contrast theme. They were drawn with dark ink on the dark card, so axes, labels, boundaries and some curves could not be read (`amd/src/canvas-lazy.js`). They are drawn again at once when the theme changes.
- Texts, legends, tables, buttons, the cells of the confusion matrix, the advice and the status bar have their own colours in the dark and the high contrast theme (variables in `styles.css`); colours are no longer written in the templates.
- A simulation opened in the dark theme gets the dark colour mode of Bootstrap from the start, not only after a click on the theme button.
- The hint of the logistic regression speaks of points with a ring, not a black ring: in the dark theme the ring is white (all five languages).
- Light theme: darker red, blue and amber for small texts that had too little contrast.

### Added
- Node.js tests of the contrast of every colour the simulations draw with (`tests/canvas.test.mjs`).

## [1.1.0] - 2026-12-27

### Added
- **Class view, Follow the teacher and Restore original** (`filter_aisim_work` and `filter_aisim_live` tables, 5 web services, capabilities, scheduled cleanup, Privacy API export/deletion, `classlive-lazy.js`, and PHPUnit tests in `tests/external/classlive_test.php`).
- Shared lazy simulation registry (`filter_aisim/registry-lazy`) used by `filter_aisim`, `qtype_aisim` and `assignsubmission_aisim`, dynamically loading only the requested simulation engine (`sims/*-lazy.js`).
- WCAG/ARIA enhancements in `sims/layout-lazy.js` (`role="status"` / `aria-live="polite"`, `role="img"` + `aria-label` on canvases, `label[for]` and `aria-valuetext` on range sliders, accessible names on selects) and `:focus-visible` outlines in `styles.css`.
- Native CSS-variable dark and high-contrast themes (`vs-dark`, `hc-black`) without `filter: invert(...)` distortion.
- Node.js unit tests (`tests/registry.test.mjs`) in CI and PHPUnit test for `filter_aisim\privacy\provider`.

### Changed
- Moved all 13 simulation engines, `layout`, `fullscreen`, `theme`, `strings`, `classlive` and `viewer` implementation to `-lazy.js` modules behind a thin `viewer.js` entry point (reducing `filter_aisim` non-lazy `first.js` footprint from 165.5 KB to 1.3 KB).

### Fixed
- Dark and high-contrast colour themes (`vs-dark`, `hc-black`) now also apply inside `qtype_aisim` (`.qtype_aisim_container`) and `assignsubmission_aisim` (`.assignsubmission_aisim_container`) containers.
- Deduplicated `js_call_amd('filter_aisim/viewer', 'init')` per page request in `text_filter::filter()` using a `WeakMap`.

## [1.0.2] - 2026-12-22

### Fixed
- The confusion matrix simulation now builds its samples from a fixed seed for each scenario, so the student, the teacher and every reload see the same numbers. Metrics saved by earlier versions came from random samples and can differ.

## [1.0.1] - 2026-12-09

### Changed
- Colour theme follows the colour mode of Moodle (Moodle 5.3 and later) until the student picks a theme with the button; older Moodle stays light. The own choice, saved under codelab_theme, always wins. Inside the workspace Bootstrap stays light, so the dark theme is not inverted twice.

## [1.0.0] - 2026-11-14

### Changed
- First stable release: maturity STABLE. Thirteen simulations; every text is a language string (English, Serbian Latin and Cyrillic,
  Slovak, Portuguese), every layout a Mustache template, teacher guide 1.5 in four languages.

## [0.14.0] - 2026-11-14

### Added
- Recurrent Neural Network simulation (`data-aisim="rnn"`, also `recurrent` and `recurrent-network`): one recurrent
  neuron h_t = tanh(w·h_(t-1) + u·x_t), y_t = v·h_t with sliders for the memory weight w, the input weight u and the
  output weight v, and training with gradient descent (+10 epochs). Charts of the sequence (input, state, output,
  target), the network unrolled over the last five steps and bars of how strongly each past input still influences
  the last output (how many inputs the network remembers). Datasets: a noisy thermometer (forecast the real
  temperature of the next hour) and a memory task (remember the first value of a sequence of length L = 3–30), which
  shows forgetting and the vanishing gradient. Book chapter 4.4.
- Teacher guide 1.5 (`docs/`): Recurrent Neural Network module in all four editions.

## [0.13.0] - 2026-11-14

### Added
- Data Preparation (EDA) simulation (`data-aisim="data-prep"`, also `data_prep` and `eda`): raw training data with
  missing values, a unit mistake (outliers) and two variables on very different scales. Statistics (minimum,
  maximum, mean, median, missing values), histograms by class, a pipeline of missing values (0, drop, mean,
  median), outliers (keep, remove) and scaling (none, min-max, z-score), and the space the k-NN model sees with the
  same scale on both axes. Accuracy and recall on clean test data. Datasets machines and patients. Book 2.6–2.8.
- Teacher guide 1.4 (`docs/`): Data Preparation module in all four editions.

## [0.12.0] - 2026-11-14

### Added
- Cross-Validation simulation (`data-aisim="cross-validation"`, also `cross_validation` and `k-fold`): the degree of a
  polynomial is the hyperparameter. The training data is split into k folds (2–10), each fold is held out once, and
  the mean and spread of the fold errors choose the degree (★). Charts of the data coloured by fold, the error of
  every fold and the training and cross-validation error by degree; 🎲 draws a new split and 🔒 unlocks a separate
  test set once. Datasets sine wave, sensor warm-up curve and very noisy measurements. Book chapters 3.9–3.11.
- Teacher guide 1.3 (`docs/`): Cross-Validation module in all four editions.

### Fixed
- `data-aisim="knn_tree"`, which the editor button writes, showed nothing; it is now an alias of `knn-tree`, and
  `data-model` chooses the initial model (k-NN or decision tree) for every k-NN alias.

## [0.11.0] - 2026-11-14

### Added
- Logistic Regression simulation (`data-aisim="logistic"`, also `logistic-regression`): two input variables,
  z = w1·x1 + w2·x2 + b, the sigmoid and a decision threshold θ. The weights are set by hand or learned with
  gradient descent on the log-loss; the probability map shows the straight decision boundary, the sigmoid chart
  places every point on the curve, and a tap on a point shows its calculation. Accuracy, precision, recall and the
  loss curve. Three datasets: machine failure, exam result (overlapping classes) and a ring that no straight line
  can separate. Book chapter 3.6.
- Teacher guide 1.2 (`docs/`): Logistic Regression module in all four editions.

### Fixed
- `data-readonly="1"`, set by the editor button's read-only option, now locks the controls of every simulation;
  the filter did not pass it to the simulations before.

## [0.10.1] - 2026-11-14

### Changed
- The layouts of the nine simulations are Mustache templates (`templates/`) rendered with `core/templates`
  instead of HTML strings in JavaScript; the shared slider is a partial. The rendered markup is unchanged
  (reviewer issue #3).
- The pixel and cell calculation boxes of Convolution and Q-Learning are built as DOM nodes, without `innerHTML`.
- CI also runs the Mustache linter.

### Fixed
- Full Moodle GPL boilerplate header in all AMD source files (reviewer issue #2).

## [0.10.0] - 2026-10-31

### Changed
- All simulation texts live in the language files (265 strings) and are loaded with `core/str`, so the simulations
  follow the user's language and can be translated in AMOS. The engines take them as `options.strings` and list the
  identifiers they use in `Engine.STRINGS`.
- Teacher guide 1.1 (`docs/`): sections for all nine simulations, a suggested lesson order and the meaning of the
  question targets; Slovak and Portuguese editions.

### Added
- Slovak and Portuguese translations; the Serbian Cyrillic translation is complete. They are kept in the repository;
  the release package contains English only (other languages go through AMOS).
- PHPUnit test that the engines, their string lists and every language file agree (keys and placeholders).

### Fixed
- Serbian words in the English interface (decision tree depth, regression and k-means labels, confusion matrix cells).

### Removed
- About 60 language strings no code used.

## [0.9.1] - 2026-10-30

### Added
- PHPUnit tests for the filter.

### Changed
- Maturity: beta.

### Removed
- Development files that only worked on the author's machine: `demo/create_moodle_demo.php` and the `test.html`
  playground (use https://sim.aiforvet.eu instead).

## [0.9.0] - 2026-10-30

### Added
- Data Split & Bias simulation (`data-aisim="data-bias"`): a k-NN model checks parts from two factories with a
  different defect rule. Sample size, share of factory B, test split and k; accuracy on the training set, on the
  held-out test set and on a representative "real world" set per factory. Shows how a biased sample hides a model
  that fails for the under-represented group, and why training accuracy (k = 1: 100%) means nothing.

## [0.8.0] - 2026-10-30

### Added
- Reinforcement Learning simulation (`data-aisim="q-learning"`): a Q-learning agent in a grid world (maze, cliff,
  near-or-far treasure) with learning rate α, discount factor γ and exploration ε. Shows state values, the best move
  per cell, the learned path from the start, the reward per episode and the Q-values of a tapped cell. Seeded
  episodes: the same settings and `data-episodes` always give the same trained agent.

## [0.7.0] - 2026-10-30

### Added
- Convolution & Image Filters simulation (`data-aisim="convolution"`): a 3×3 kernel over a 28×28 grayscale image
  (shapes, stripes, smiley, shapes with noise). Ready-made filters (blur, Gaussian blur, sharpen, Sobel, Laplacian,
  emboss) or typed weights, divisor and absolute value. Tapping a pixel shows its calculation. With a target filter
  (`data-target`) the output is compared with the target image (R²); `data-presets="false"` hides the ready-made filters.

## [0.6.0] - 2026-10-30

### Added
- Perceptron & Neural Network simulation (`data-aisim="neural-network"`): datasets linear / XOR / circle in a circle,
  0–2 hidden layers with 1–8 neurons, sigmoid / tanh / ReLU, learning rate, live decision boundary, network drawing
  (line width = weight) and loss curve. Seeded data and weights: the same settings and `data-epochs` give the same
  trained network.

### Changed
- `.gitattributes`: LF line endings, as in the other aisim plugins.

### Removed
- The demo course backup (`demo/aiforvet_simulations_demo_course.mbz`) and the teacher guide section on restoring it.

## [0.5.0] - 2026-10-28

### Added
- `KMeansSim`: Interactive unsupervised K-Means clustering simulation engine.
- Step-by-step execution: Alternating assignment phase (lines to centroids) and update phase (centroids moving to cluster mean).
- Live Inertia (WCSS) calculation and Elbow Method plot ($K=1\dots 6$).
- Random centroid re-seeding to explore local minima sensitivity.
- Interactive custom data point insertion on canvas click.
- 5th demo lesson: `demo/05_kmeans_klasterovanje.html`.
- 5th activity in Moodle 4.5 demo course (ID=77).
- Full compilation of AMD modules via Moodle Grunt with 0 ESLint errors.

## [0.4.0] - 2026-10-28

### Added
- `KnnTreeSim`: Interactive 2D decision boundary visualizer comparing k-Nearest Neighbors (k-NN) and Decision Trees.
- Fast 2D decision space rasterizer rendering smooth vs orthogonal (axis-aligned) decision boundaries.
- Interactive mouse hover in k-NN mode highlighting the $k$ nearest neighbors with dashed distance vectors and enclosing circle.
- 4th demo lesson: `demo/04_granice_odlucivanja.html`.

## [0.3.0] - 2026-10-28

### Added
- `RegressionSim`: Interactive polynomial curve fitting, degree tuning ($d=1\dots 9$), and Ridge regularization ($\lambda$).
- Automatic Least Squares solver with Ridge penalty: $(X^T X + \lambda I) w = X^T y$ via Gaussian elimination.
- Live Model Complexity vs Error (U-Curve) plotting Train MSE vs Validation MSE.
- 3rd demo lesson: `demo/03_polinomska_regresija.html`.

## [0.2.0] - 2026-10-28

### Added
- `ConfusionMatrixSim`: Interactive 2x2 confusion matrix and classification threshold tuner.
- Probability density curves with draggable threshold handle $\theta$.
- Real-time performance metrics (Accuracy, Precision, Recall, F1-score) with animated progress indicators.
- Live ROC curve ($FPR$ vs $TPR$) with AUC computation and operating point tracking.
- 2nd demo lesson: `demo/02_matrica_konfuzije.html`.

## [0.1.0] - 2026-10-28

### Added
- Initial project structure for `filter_aisim` supporting Moodle 4.5 to 5.3.
- `GradientDescentSim`: Interactive 2D gradient descent lab supporting convex and non-convex cost functions.
- Trilingual localization (`en`, `sr_lt`, `sr_cr`).
- Moodle Plugin CI workflow for GitHub Actions.
- Standalone test playground (`test.html`) and 1st demo lesson (`demo/01_gradijentni_spust.html`).
