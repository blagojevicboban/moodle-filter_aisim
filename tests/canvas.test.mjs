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
 * Node.js unit tests for the colours of the drawings in the dark and the high contrast theme.
 *
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {themedColour} from 'filter_aisim/canvas-lazy';

const PAPER = {'vs-dark': '#1e293b', 'hc-black': '#000000'};

const luminance = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
    .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);

const contrast = (a, b) => {
    const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
    return (x + 0.05) / (y + 0.05);
};

test('the light theme and unknown colours stay as they are', () => {
    assert.equal(themedColour('#0f172a', 'vs'), '#0f172a');
    assert.equal(themedColour('#0f172a', undefined), '#0f172a');
    assert.equal(themedColour('rgb(255, 255, 255)', 'vs-dark'), 'rgb(255, 255, 255)');
});

test('transparency is kept', () => {
    assert.equal(themedColour('#2563eb33', 'vs-dark'), '#60a5fa33');
    assert.equal(themedColour('rgba(37, 99, 235, 0.15)', 'vs-dark'), 'rgba(96, 165, 250, 0.15)');
    assert.equal(themedColour('rgba(34, 112, 122, 0.5)', 'vs-dark'), 'rgba(34, 112, 122, 0.5)');
});

test('ink and curves of every simulation are visible on the dark card', () => {
    const folder = new URL('../amd/src/sims/', import.meta.url);
    const paper = ['#ffffff', '#f8fafc', '#e2e8f0', '#cbd5e1', '#fca5a5', '#86efac', '#fde68a'];
    for (const file of readdirSync(folder)) {
        const colours = readFileSync(new URL(file, folder), 'utf8').match(/#[0-9a-f]{6}\b/gi) || [];
        for (const colour of new Set(colours.map((c) => c.toLowerCase()).filter((c) => !paper.includes(c)))) {
            for (const [theme, card] of Object.entries(PAPER)) {
                const ratio = contrast(themedColour(colour, theme), card);
                assert.ok(ratio >= 4.5, `${file}: ${colour} has contrast ${ratio.toFixed(1)} in ${theme}`);
            }
        }
    }
});

test('letters of the Q-learning grid are readable on its cells', () => {
    for (const theme of Object.keys(PAPER)) {
        for (const cell of ['#fca5a5', '#86efac', '#fde68a', '#f8fafc']) {
            assert.ok(contrast(themedColour('#0f172a', theme), themedColour(cell, theme)) >= 4.5, `${cell} in ${theme}`);
        }
    }
});
