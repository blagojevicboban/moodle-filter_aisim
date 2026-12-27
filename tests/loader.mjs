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
 * Node.js custom loader that maps Moodle AMD specifiers (filter_aisim/* and core/*) for unit tests.
 *
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

import path from 'node:path';
import {pathToFileURL} from 'node:url';

const amdRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..', 'amd', 'src');

const STUBS = {
    'core/str': 'export const getStrings = async(list) => list.map((x) => x.key); export const getString = async(k) => k;',
    'core/templates': 'export default {renderForPromise: async() => ({html: "", js: ""}), replaceNodeContents: () => {}};',
    'core/notification': 'export default {exception: (e) => { throw e; }};',
    'core_filters/events': 'export const eventTypes = {filterContentUpdated: "filterContentUpdated"};',
};

/**
 * Resolve Moodle AMD module specifiers to local amd/src files or virtual stubs.
 *
 * @param {string} specifier
 * @param {Object} context
 * @param {Function} nextResolve
 * @returns {Promise<Object>}
 */
export async function resolve(specifier, context, nextResolve) {
    if (Object.prototype.hasOwnProperty.call(STUBS, specifier)) {
        return {shortCircuit: true, url: `aisim-stub:${specifier}`};
    }
    if (specifier.startsWith('filter_aisim/')) {
        const rel = specifier.slice('filter_aisim/'.length) + '.js';
        return {shortCircuit: true, url: pathToFileURL(path.join(amdRoot, rel)).href};
    }
    return nextResolve(specifier, context);
}

/**
 * Load virtual stub modules for Moodle core/* dependencies.
 *
 * @param {string} url
 * @param {Object} context
 * @param {Function} nextLoad
 * @returns {Promise<Object>}
 */
export async function load(url, context, nextLoad) {
    if (url.startsWith('aisim-stub:')) {
        const key = url.slice('aisim-stub:'.length);
        return {shortCircuit: true, format: 'module', source: STUBS[key]};
    }
    return nextLoad(url, context);
}
