<?php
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
 * Privacy provider tests for filter_aisim.
 *
 * @package    filter_aisim
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 */

namespace filter_aisim\privacy;

use core_privacy\local\metadata\collection;

/**
 * Unit tests for the filter_aisim privacy provider.
 *
 * @package    filter_aisim
 * @copyright  2026 Boban Blagojević
 * @license    http://www.gnu.org/copyleft/gpl.html GNU GPL v3 or later
 * @covers     \filter_aisim\privacy\provider
 */
final class provider_test extends \advanced_testcase {
    /**
     * The privacy provider describes both filter_aisim_work and filter_aisim_live tables.
     */
    public function test_get_metadata(): void {
        $collection = new collection('filter_aisim');
        $collection = provider::get_metadata($collection);
        $items = $collection->get_collection();
        $names = array_map(static fn($item) => $item->get_name(), $items);
        $this->assertContains('filter_aisim_work', $names);
        $this->assertContains('filter_aisim_live', $names);
    }
}
