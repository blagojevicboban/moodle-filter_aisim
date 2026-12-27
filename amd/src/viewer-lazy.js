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
 * Lazy AI Simulation viewer AMD module.
 *
 * Scans the page for [data-aisim] elements, dynamically mounts only the requested simulation engines,
 * and attaches Class view / Follow the teacher when enabled for the page.
 *
 * @module     filter_aisim/viewer-lazy
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

import {eventTypes} from 'core_filters/events';
import Notification from 'core/notification';
import {mountElement, safeParse} from 'filter_aisim/registry-lazy';

const SELECTOR = '[data-aisim]';
let initialised = false;
let pageWork = null;

/**
 * Build restored engine options from a serialized classlive state JSON.
 *
 * @param {Object} mounted Mount metadata from mountElement()
 * @param {string} json Serialized state
 * @returns {Object}
 */
const restoreOptions = (mounted, json) => {
    const opts = {...mounted.baseOptions};
    const saved = safeParse(json);
    if (saved && saved.parameters && typeof saved.parameters === 'object') {
        const [scenKey] = mounted.spec.scenario;
        if (saved.parameters[scenKey] !== undefined) {
            opts[scenKey] = saved.parameters[scenKey];
        }
        Object.entries(mounted.spec.restore).forEach(([src, dst]) => {
            if (saved.parameters[src] !== undefined) {
                opts[dst] = saved.parameters[src];
            }
        });
    }
    return opts;
};

/**
 * Mount one [data-aisim] element and optionally attach Class view / Follow the teacher.
 *
 * @param {HTMLElement} el
 * @param {Object|null} work
 * @returns {Promise<void>}
 */
const mountOne = async(el, work) => {
    const listeners = [];
    let currentState = '';
    let suppress = false;

    const handleChange = (state) => {
        const json = JSON.stringify(state);
        currentState = json;
        if (suppress) {
            return;
        }
        listeners.forEach((fn) => fn(json));
    };

    const mounted = await mountElement(el, {onChange: handleChange});
    if (!mounted) {
        return;
    }

    const canLive = work && work.contextid && (work.share || work.view || work.broadcast || work.follow);
    if (!canLive || el.getAttribute('data-readonly') === '1' || el.closest('.que')) {
        return;
    }

    if (!currentState) {
        currentState = JSON.stringify({simtype: mounted.key, parameters: mounted.baseOptions});
    }
    const original = currentState;
    const {attach} = await import('filter_aisim/classlive-lazy');
    await attach({
        adapter: {
            root: el,
            editable: true,
            original,
            getState: () => currentState,
            setState: (json) => {
                suppress = true;
                currentState = json;
                new mounted.Engine(el, {
                    ...restoreOptions(mounted, json),
                    onChange: handleChange,
                    strings: mounted.strings,
                });
                suppress = false;
            },
            onChange: (fn) => {
                listeners.push(fn);
            },
            mount: (target, json) => {
                new mounted.Engine(target, {
                    ...restoreOptions(mounted, json),
                    readonly: true,
                    onChange: null,
                    strings: mounted.strings,
                });
            },
        },
        work,
    });
};

/**
 * Mount simulations on elements matching SELECTOR.
 *
 * @param {HTMLElement|Document} root
 */
const mount = (root) => {
    if (!root || !root.querySelectorAll) {
        return;
    }
    root.querySelectorAll(SELECTOR).forEach((el) => {
        if (el.dataset.aisimMounted) {
            return;
        }
        el.dataset.aisimMounted = 'true';
        mountOne(el, pageWork).catch(Notification.exception);
    });
};

/**
 * Initialize the viewer.
 *
 * @param {Object|null} [work]
 */
export const init = (work = null) => {
    if (work) {
        pageWork = work;
    }
    mount(document);
    if (!initialised) {
        initialised = true;
        document.addEventListener(eventTypes.filterContentUpdated, (e) => {
            mount(e.detail && e.detail.nodes ? e.detail.nodes[0] : document);
        });
    }
};
