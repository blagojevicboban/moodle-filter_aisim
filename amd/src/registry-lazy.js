// This file is part of Moodle - http://moodle.org/
//
// Moodle is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Moodle is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Moodle.  If not, see <http://www.gnu.org/licenses/>.

/**
 * Shared lazy registry for all 13 AI simulation engines.
 *
 * Each simulation engine is dynamically imported only when mounted, keeping Moodle's global first.js small
 * and avoiding loading unused engines. Shared by filter_aisim, qtype_aisim and assignsubmission_aisim.
 *
 * @module     filter_aisim/registry-lazy
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

import {load as loadStrings} from 'filter_aisim/strings-lazy';

/**
 * Read a data-* attribute, falling back to a default when it is missing or empty.
 *
 * @param {HTMLElement} el
 * @param {string} name Attribute name without the data- prefix
 * @param {*} fallback
 * @returns {*}
 */
const attr = (el, name, fallback) => el.getAttribute('data-' + name) || fallback;

/**
 * Canonical specifications of all 13 simulations: dynamic loader, scenario option and valid choices
 * ([value, filter_aisim string key]), saved-state restore mapping, and data-* reader.
 */
export const SPECS = {
    'gradient_descent': {
        load: () => import('filter_aisim/sims/gradient_descent-lazy').then((m) => m.GradientDescentSim),
        scenario: ['profile', 'convex'],
        scenarios: [['convex', 'gd_convex'], ['nonconvex', 'gd_nonconvex'], ['plateau', 'gd_plateau']],
        restore: {w: 'w0', learningRate: 'lr'},
        fromElement: (el) => ({
            profile: attr(el, 'profile', 'convex'),
            lr: attr(el, 'lr', ''),
            w0: attr(el, 'w0', ''),
        }),
    },
    'confusion_matrix': {
        load: () => import('filter_aisim/sims/confusion_matrix-lazy').then((m) => m.ConfusionMatrixSim),
        scenario: ['scenario', 'quality'],
        scenarios: [
            ['quality', 'cm_scenarios_quality_name'],
            ['medical', 'cm_scenarios_medical_name'],
            ['spam', 'cm_scenarios_spam_name'],
        ],
        restore: {threshold: 'threshold'},
        fromElement: (el) => ({
            scenario: attr(el, 'scenario', 'quality'),
            threshold: attr(el, 'threshold', 0.50),
        }),
    },
    'regression': {
        load: () => import('filter_aisim/sims/regression-lazy').then((m) => m.RegressionSim),
        scenario: ['dataset', 'sine'],
        scenarios: [
            ['sine', 'reg_datasets_sine'],
            ['quadratic', 'reg_datasets_quadratic'],
            ['engine', 'reg_datasets_engine'],
        ],
        restore: {degree: 'degree', lambda: 'lambda'},
        fromElement: (el) => ({
            dataset: attr(el, 'dataset', 'sine'),
            degree: attr(el, 'degree', 3),
            lambda: attr(el, 'lambda', 0.0),
        }),
    },
    'knn_tree': {
        load: () => import('filter_aisim/sims/knn_tree-lazy').then((m) => m.KnnTreeSim),
        scenario: ['dataset', 'moons'],
        scenarios: [
            ['moons', 'knn_datasets_moons'],
            ['circles', 'knn_datasets_circles'],
            ['blobs', 'knn_datasets_blobs'],
        ],
        restore: {model: 'model', k: 'k', depth: 'depth'},
        fromElement: (el, defaults = {}) => ({
            model: attr(el, 'model', defaults.model || 'knn'),
            dataset: attr(el, 'dataset', 'moons'),
            k: attr(el, 'k', 3),
            depth: attr(el, 'depth', 3),
        }),
    },
    'kmeans': {
        load: () => import('filter_aisim/sims/kmeans-lazy').then((m) => m.KMeansSim),
        scenario: ['dataset', 'blobs3'],
        scenarios: [
            ['blobs3', 'km_datasets_blobs3'],
            ['blobs4', 'km_datasets_blobs4'],
            ['uniform', 'km_datasets_uniform'],
        ],
        restore: {k: 'k'},
        fromElement: (el) => ({
            dataset: attr(el, 'dataset', 'blobs3'),
            k: attr(el, 'k', 3),
        }),
    },
    'neural_network': {
        load: () => import('filter_aisim/sims/neural_network-lazy').then((m) => m.NeuralNetworkSim),
        scenario: ['dataset', 'xor'],
        scenarios: [
            ['linear', 'nn_datasets_linear'],
            ['xor', 'nn_datasets_xor'],
            ['circles', 'nn_datasets_circles'],
        ],
        restore: {layers: 'layers', neurons: 'neurons', activation: 'activation', lr: 'lr', seed: 'seed', epochs: 'epochs'},
        fromElement: (el) => ({
            dataset: attr(el, 'dataset', 'xor'),
            layers: attr(el, 'layers', 0),
            neurons: attr(el, 'neurons', 4),
            activation: attr(el, 'activation', 'tanh'),
            lr: attr(el, 'lr', 0.3),
            seed: attr(el, 'seed', 1),
            epochs: attr(el, 'epochs', 0),
        }),
    },
    'convolution': {
        load: () => import('filter_aisim/sims/convolution-lazy').then((m) => m.ConvolutionSim),
        scenario: ['image', 'shapes'],
        scenarios: [
            ['shapes', 'conv_images_shapes'],
            ['stripes', 'conv_images_stripes'],
            ['face', 'conv_images_face'],
            ['noisy', 'conv_images_noisy'],
        ],
        restore: {kernel: 'kernel', divisor: 'divisor', abs: 'abs'},
        fromElement: (el) => ({
            image: attr(el, 'image', 'shapes'),
            preset: attr(el, 'preset', 'identity'),
            kernel: attr(el, 'kernel', ''),
            divisor: attr(el, 'divisor', ''),
            abs: attr(el, 'abs', undefined),
            target: attr(el, 'target', ''),
            presets: attr(el, 'presets', true),
        }),
    },
    'q_learning': {
        load: () => import('filter_aisim/sims/q_learning-lazy').then((m) => m.QLearningSim),
        scenario: ['map', 'maze'],
        scenarios: [
            ['maze', 'ql_maps_maze'],
            ['cliff', 'ql_maps_cliff'],
            ['treasure', 'ql_maps_treasure'],
        ],
        restore: {alpha: 'alpha', gamma: 'gamma', epsilon: 'epsilon', seed: 'seed', episodes: 'episodes'},
        fromElement: (el) => ({
            map: attr(el, 'map', 'maze'),
            alpha: attr(el, 'alpha', 0.5),
            gamma: attr(el, 'gamma', 0.9),
            epsilon: attr(el, 'epsilon', 0.2),
            seed: attr(el, 'seed', 1),
            episodes: attr(el, 'episodes', 0),
        }),
    },
    'data_bias': {
        load: () => import('filter_aisim/sims/data_bias-lazy').then((m) => m.DataBiasSim),
        scenario: ['population', 'shifted'],
        scenarios: [
            ['shifted', 'db_populations_shifted'],
            ['similar', 'db_populations_similar'],
        ],
        restore: {n: 'n', share: 'share', test: 'test', k: 'k', seed: 'seed'},
        fromElement: (el) => ({
            population: attr(el, 'population', 'shifted'),
            n: attr(el, 'n', 200),
            share: attr(el, 'share', 5),
            test: attr(el, 'test', 25),
            k: attr(el, 'k', 5),
            seed: attr(el, 'seed', 1),
        }),
    },
    'logistic': {
        load: () => import('filter_aisim/sims/logistic-lazy').then((m) => m.LogisticSim),
        scenario: ['dataset', 'machine'],
        scenarios: [
            ['machine', 'log_datasets_machine'],
            ['exam', 'log_datasets_exam'],
            ['ring', 'log_datasets_ring'],
        ],
        restore: {w1: 'w1', w2: 'w2', b: 'b', threshold: 'threshold', lr: 'lr', epochs: 'epochs'},
        fromElement: (el) => ({
            dataset: attr(el, 'dataset', 'machine'),
            w1: attr(el, 'w1', 0),
            w2: attr(el, 'w2', 0),
            b: attr(el, 'b', 0),
            threshold: attr(el, 'threshold', 0.5),
            lr: attr(el, 'lr', 0.5),
        }),
    },
    'cross_validation': {
        load: () => import('filter_aisim/sims/cross_validation-lazy').then((m) => m.CrossValidationSim),
        scenario: ['dataset', 'sine'],
        scenarios: [
            ['sine', 'cv_datasets_sine'],
            ['sensor', 'cv_datasets_sensor'],
            ['noisy', 'cv_datasets_noisy'],
        ],
        restore: {k: 'k', degree: 'degree', seed: 'seed', tested: 'tested'},
        fromElement: (el) => ({
            dataset: attr(el, 'dataset', 'sine'),
            k: attr(el, 'k', 5),
            degree: attr(el, 'degree', 1),
            seed: attr(el, 'seed', 1),
            tested: attr(el, 'tested', '0'),
        }),
    },
    'data_prep': {
        load: () => import('filter_aisim/sims/data_prep-lazy').then((m) => m.DataPrepSim),
        scenario: ['dataset', 'machine'],
        scenarios: [
            ['machine', 'dp_datasets_machine'],
            ['patients', 'dp_datasets_patients'],
        ],
        restore: {missing: 'missing', outliers: 'outliers', scaling: 'scaling', k: 'k'},
        fromElement: (el) => ({
            dataset: attr(el, 'dataset', 'machine'),
            missing: attr(el, 'missing', 'zero'),
            outliers: attr(el, 'outliers', 'keep'),
            scaling: attr(el, 'scaling', 'none'),
            k: attr(el, 'k', 5),
        }),
    },
    'rnn': {
        load: () => import('filter_aisim/sims/rnn-lazy').then((m) => m.RnnSim),
        scenario: ['dataset', 'temperature'],
        scenarios: [
            ['temperature', 'rnn_datasets_temperature'],
            ['memory', 'rnn_datasets_memory'],
        ],
        restore: {w: 'w', u: 'u', v: 'v', length: 'length'},
        fromElement: (el) => ({
            dataset: attr(el, 'dataset', 'temperature'),
            length: attr(el, 'length', 10),
            w: attr(el, 'w', 0.5),
            u: attr(el, 'u', 1),
            v: attr(el, 'v', 1),
        }),
    },
};

/** Aliases accepted in data-aisim attributes -> [canonicalKey, defaultOverrides]. */
export const ALIASES = {
    'gradient-descent': ['gradient_descent'],
    'gradient_descent': ['gradient_descent'],
    'confusion-matrix': ['confusion_matrix'],
    'confusion_matrix': ['confusion_matrix'],
    'regression': ['regression'],
    'polynomial-regression': ['regression'],
    'knn-tree': ['knn_tree', {model: 'knn'}],
    'knn_tree': ['knn_tree', {model: 'knn'}],
    'knn': ['knn_tree', {model: 'knn'}],
    'decision-tree': ['knn_tree', {model: 'tree'}],
    'kmeans': ['kmeans'],
    'k-means': ['kmeans'],
    'neural-network': ['neural_network'],
    'neural_network': ['neural_network'],
    'perceptron': ['neural_network'],
    'convolution': ['convolution'],
    'image-filters': ['convolution'],
    'q-learning': ['q_learning'],
    'q_learning': ['q_learning'],
    'reinforcement-learning': ['q_learning'],
    'data-bias': ['data_bias'],
    'data_bias': ['data_bias'],
    'data-split': ['data_bias'],
    'logistic': ['logistic'],
    'logistic-regression': ['logistic'],
    'logistic_regression': ['logistic'],
    'cross-validation': ['cross_validation'],
    'cross_validation': ['cross_validation'],
    'k-fold': ['cross_validation'],
    'data-prep': ['data_prep'],
    'data_prep': ['data_prep'],
    'eda': ['data_prep'],
    'rnn': ['rnn'],
    'recurrent': ['rnn'],
    'recurrent-network': ['rnn'],
};

/**
 * Resolve any simulation name or alias to its canonical key and optional defaults.
 *
 * @param {string} name
 * @returns {{key: string, defaults: Object}|null}
 */
export const resolveAlias = (name) => {
    if (!name || !Object.prototype.hasOwnProperty.call(ALIASES, name)) {
        return null;
    }
    const [key, defaults = {}] = ALIASES[name];
    return {key, defaults};
};

/**
 * Parse an optional JSON string safely.
 *
 * @param {string} raw
 * @returns {Object|null}
 */
export const safeParse = (raw) => {
    if (!raw) {
        return null;
    }
    try {
        const parsed = JSON.parse(raw);
        return parsed && typeof parsed === 'object' ? parsed : null;
    } catch (e) {
        return null;
    }
};

/**
 * Build simulation engine options from teacher config and saved student state.
 *
 * @param {string} simType Canonical simulation key
 * @param {Object} config Teacher settings ({scenario, simconfig})
 * @param {Object|null} saved Saved student state ({parameters})
 * @param {Object} [extra] Additional options (e.g. {readonly, onChange})
 * @returns {Object}
 */
export const buildOptions = (simType, config = {}, saved = null, extra = {}) => {
    const spec = SPECS[simType];
    const opts = {...extra};
    const parsedConfig = safeParse(config.simconfig);
    if (parsedConfig) {
        Object.assign(opts, parsedConfig);
    }
    const [scenKey, scenDef] = spec.scenario;
    opts[scenKey] = config.scenario || opts[scenKey] || scenDef;
    if (saved && saved.parameters && typeof saved.parameters === 'object') {
        Object.entries(spec.restore).forEach(([src, dst]) => {
            if (saved.parameters[src] !== undefined) {
                opts[dst] = saved.parameters[src];
            }
        });
    }
    return opts;
};

/**
 * Mount an embedded [data-aisim] element by dynamically loading only its engine and strings.
 *
 * @param {HTMLElement} el
 * @param {Object} [extra] Optional extra options (e.g. {onChange})
 * @returns {Promise<{key: string, spec: Object, Engine: Function, strings: Object, baseOptions: Object}|null>}
 */
export const mountElement = async(el, extra = {}) => {
    const resolved = resolveAlias(el.getAttribute('data-aisim'));
    if (!resolved) {
        return null;
    }
    const spec = SPECS[resolved.key];
    const Engine = await spec.load();
    const strings = await loadStrings(Engine.STRINGS);
    const baseOptions = {
        ...spec.fromElement(el, resolved.defaults),
        readonly: attr(el, 'readonly', '0') === '1',
    };
    new Engine(el, {...baseOptions, ...extra, strings});
    return {key: resolved.key, spec, Engine, strings, baseOptions};
};

/**
 * Mount a simulation for qtype_aisim or assignsubmission_aisim.
 *
 * @param {HTMLElement} container
 * @param {string} simType
 * @param {Object} config
 * @param {Object|null} saved
 * @param {Object} [extra]
 * @returns {Promise<Object|null>}
 */
export const mountSimulation = async(container, simType, config = {}, saved = null, extra = {}) => {
    const resolved = resolveAlias(simType);
    if (!resolved) {
        return null;
    }
    const spec = SPECS[resolved.key];
    const Engine = await spec.load();
    const strings = await loadStrings(Engine.STRINGS);
    const options = {
        ...buildOptions(resolved.key, config, saved, extra),
        strings,
    };
    return new Engine(container, options);
};
