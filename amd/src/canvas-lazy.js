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
 * Colours of the drawings. The simulations draw with the colours of the light theme; in the dark and the high contrast
 * theme (attribute data-labtheme of the workspace, see theme-lazy.js) the context of the canvas puts the matching light
 * ink in their place, so a drawing stays readable on the dark card and keeps the same meaning as its legend in styles.css.
 *
 * @module     filter_aisim/canvas-lazy
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

/** Colours on a dark card by the colour of the light theme. */
const DARK = {
    // Ink, labels, grid lines and paper.
    '#0f172a': '#f1f5f9',
    '#334155': '#cbd5e1',
    '#475569': '#cbd5e1',
    '#64748b': '#94a3b8',
    '#cbd5e1': '#475569',
    '#e2e8f0': '#475569',
    '#f8fafc': '#1e293b',
    '#ffffff': '#1e293b',
    // Classes, curves and folds.
    '#2563eb': '#60a5fa',
    '#0284c7': '#38bdf8',
    '#0891b2': '#22d3ee',
    '#0f766e': '#2dd4bf',
    '#22707a': '#5eead4',
    '#16a34a': '#4ade80',
    '#65a30d': '#a3e635',
    '#d97706': '#f59e0b',
    '#ea580c': '#fb923c',
    '#dc2626': '#f87171',
    '#ef4444': '#f87171',
    '#db2777': '#f472b6',
    '#7c3aed': '#a78bfa',
    '#9333ea': '#c084fc',
    '#a855f7': '#c084fc',
    // Cells of the Q-learning grid, with light letters on them.
    '#fca5a5': '#7f1d1d',
    '#86efac': '#166534',
    '#fde68a': '#854d0e',
};

/** What the high contrast theme changes further: white ink on black. */
const CONTRAST = {
    ...DARK,
    '#0f172a': '#ffffff',
    '#334155': '#ffffff',
    '#475569': '#ffffff',
    '#64748b': '#e2e8f0',
    '#94a3b8': '#e2e8f0',
    '#cbd5e1': '#94a3b8',
    '#e2e8f0': '#64748b',
    '#f8fafc': '#000000',
    '#ffffff': '#000000',
};

const PALETTES = {'vs-dark': DARK, 'hc-black': CONTRAST};

/** Transparent fills that lie under light letters, so they stay as deep as they are. */
const DEEP = ['#22707a', '#a855f7', '#dc2626'];

const themed = new WeakSet();

/**
 * The three numbers of a #rrggbb colour as text for rgba().
 *
 * @param {string} hex
 * @returns {string}
 */
const numbers = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)).join(', ');

/**
 * The colour to draw with in a theme.
 *
 * @param {string} colour colour of the light theme: #rrggbb, #rrggbbaa or rgba(r, g, b, a); others are left as they are
 * @param {string} [theme] vs, vs-dark or hc-black
 * @returns {string}
 */
export const themedColour = (colour, theme) => {
    const palette = PALETTES[theme];
    if (!palette || typeof colour !== 'string') {
        return colour;
    }
    if (/^#[0-9a-f]{6}([0-9a-f]{2})?$/i.test(colour)) {
        const base = colour.slice(0, 7).toLowerCase();
        return palette[base] ? palette[base] + colour.slice(7) : colour;
    }
    const parts = colour.match(/^rgba\((\d+), ?(\d+), ?(\d+), ?([^)]+)\)$/);
    if (!parts) {
        return colour;
    }
    const base = '#' + parts.slice(1, 4).map((n) => Number(n).toString(16).padStart(2, '0')).join('');
    return palette[base] && !DEEP.includes(base) ? `rgba(${numbers(palette[base])}, ${parts[4]})` : colour;
};

/**
 * The 2D context of a canvas whose fillStyle and strokeStyle follow the theme of the workspace.
 *
 * @param {HTMLCanvasElement} canvas
 * @returns {CanvasRenderingContext2D}
 */
export const themedContext = (canvas) => {
    const ctx = canvas.getContext('2d');
    if (themed.has(ctx)) {
        return ctx;
    }
    themed.add(ctx);
    ['fillStyle', 'strokeStyle'].forEach((name) => {
        const {set} = Object.getOwnPropertyDescriptor(CanvasRenderingContext2D.prototype, name);
        let given = '#000000';
        Object.defineProperty(ctx, name, {
            get: () => given,
            set: (colour) => {
                given = colour;
                set.call(ctx, themedColour(colour, canvas.closest('[data-labtheme]')?.dataset.labtheme));
            },
        });
    });
    return ctx;
};

/**
 * Draw again whenever the theme of a workspace changes.
 *
 * @param {HTMLElement} root the workspace with the attribute data-labtheme
 * @param {Function} draw
 */
export const redrawOnTheme = (root, draw) => {
    let shown = root.dataset.labtheme;
    new MutationObserver(() => {
        if (root.dataset.labtheme !== shown) {
            shown = root.dataset.labtheme;
            draw();
        }
    }).observe(root, {attributes: true, attributeFilter: ['data-labtheme']});
};
