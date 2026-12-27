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
 * Node.js unit tests for filter_aisim shared lazy registry and simulation engine modules.
 *
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import {SPECS, ALIASES, resolveAlias, safeParse, buildOptions} from 'filter_aisim/registry-lazy';

test('registry exposes all 13 canonical simulations with valid scenarios and dynamic loaders', () => {
    const keys = Object.keys(SPECS);
    assert.equal(keys.length, 13);
    for (const key of keys) {
        const spec = SPECS[key];
        assert.equal(typeof spec.load, 'function', `${key} has loader`);
        assert.equal(Array.isArray(spec.scenario), true, `${key} has scenario tuple`);
        assert.equal(spec.scenario.length, 2, `${key} scenario tuple length`);
        assert.equal(Array.isArray(spec.scenarios), true, `${key} has scenarios list`);
        assert.ok(spec.scenarios.length >= 2, `${key} has at least 2 scenarios`);
        const defaultScen = spec.scenario[1];
        assert.ok(
            spec.scenarios.some(([val]) => val === defaultScen),
            `${key} default scenario '${defaultScen}' is listed in scenarios`
        );
        assert.equal(typeof spec.fromElement, 'function', `${key} has fromElement`);
    }
});

test('all aliases resolve to valid canonical simulations', () => {
    for (const alias of Object.keys(ALIASES)) {
        const resolved = resolveAlias(alias);
        assert.ok(resolved, `alias '${alias}' resolves`);
        assert.ok(Object.prototype.hasOwnProperty.call(SPECS, resolved.key), `alias '${alias}' -> '${resolved.key}'`);
    }
    assert.deepEqual(resolveAlias('decision-tree'), {key: 'knn_tree', defaults: {model: 'tree'}});
    assert.deepEqual(resolveAlias('knn'), {key: 'knn_tree', defaults: {model: 'knn'}});
    assert.equal(resolveAlias('nonexistent-sim'), null);
    assert.equal(resolveAlias(''), null);
});

test('safeParse handles valid JSON objects, empty input and malformed JSON', () => {
    assert.deepEqual(safeParse('{"target":"sobelx","presets":false}'), {target: 'sobelx', presets: false});
    assert.equal(safeParse(''), null);
    assert.equal(safeParse(null), null);
    assert.equal(safeParse('{bad json'), null);
    assert.equal(safeParse('"string"'), null);
});

test('buildOptions merges simconfig, scenario and saved student parameters in priority order', () => {
    const opts = buildOptions(
        'regression',
        {scenario: 'engine', simconfig: '{"degree":5,"lambda":0.1}'},
        {parameters: {degree: 3, lambda: 0.02}},
        {readonly: true}
    );
    assert.equal(opts.dataset, 'engine');
    assert.equal(opts.degree, 3);
    assert.equal(opts.lambda, 0.02);
    assert.equal(opts.readonly, true);

    const defaults = buildOptions('confusion_matrix', {}, null);
    assert.equal(defaults.scenario, 'quality');
});

test('every simulation engine loads dynamically and exposes non-empty STRINGS', async() => {
    for (const [key, spec] of Object.entries(SPECS)) {
        const Engine = await spec.load();
        assert.equal(typeof Engine, 'function', `${key} exports class`);
        assert.ok(Array.isArray(Engine.STRINGS) && Engine.STRINGS.length > 0, `${key} defines STRINGS`);
    }
});
