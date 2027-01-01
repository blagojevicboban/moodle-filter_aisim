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
 * Thin entry point for AI Simulations Viewer: loads the lazy viewer bundle only when needed.
 *
 * @module     filter_aisim/viewer
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

/**
 * Initialize the viewer by loading the lazy implementation on demand.
 *
 * @param {Object|null} [work] Class view / Follow the teacher capabilities for this page
 * @param {Object|null} [tutor] Lab Tutor config (local_labtutor), null when off
 */
export const init = (work = null, tutor = null) => {
    import('filter_aisim/viewer-lazy').then((mod) => {
        mod.init(work, tutor);
        return null;
    }).catch(() => null);
};
