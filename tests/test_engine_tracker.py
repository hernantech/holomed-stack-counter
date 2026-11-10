"""IslandTracker: stable island ids across engine reads (spec §2.6)."""
import unittest

from offload.engines import IslandTracker

A, B, C = [100, 100, 300, 400], [800, 200, 1100, 600], [1400, 300, 1600, 500]


def islands(*boxes):
    return [dict(xyxy=list(b)) for b in boxes]


def shifted(box, dx, dy):
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


class TrackerTests(unittest.TestCase):
    def test_same_boxes_keep_ids(self):
        t = IslandTracker()
        first = t.assign(islands(A, B, C))
        self.assertEqual(first, [1, 2, 3])
        for _ in range(3):
            self.assertEqual(t.assign(islands(A, B, C)), first)

    def test_small_shift_keeps_ids(self):
        t = IslandTracker()
        first = t.assign(islands(A, B, C))
        self.assertEqual(t.assign(islands(shifted(A, 12, -8), shifted(B, -20, 15), shifted(C, 5, 5))), first)

    def test_large_shift_without_overlap_matches_by_centre(self):
        t = IslandTracker()
        t.assign(islands(A))
        # IoU with the old box is 0.18 (< 0.3), but the centre moved less than half the long side (150 px).
        self.assertEqual(t.assign(islands(shifted(A, 140, 0))), [1])
        self.assertEqual(t.assign(islands(shifted(A, 140 + 160, 0))), [2])  # 160 px > 150: a new island

    def test_reordered_instances_follow_geometry(self):
        t = IslandTracker()
        a, b, c = t.assign(islands(A, B, C))
        self.assertEqual(t.assign(islands(C, A, B)), [c, a, b])

    def test_two_islands_swapping_list_order_keep_ids(self):
        t = IslandTracker()
        a, b = t.assign(islands(A, B))
        for _ in range(3):
            self.assertEqual(t.assign(islands(B, A)), [b, a])
            self.assertEqual(t.assign(islands(A, B)), [a, b])

    def test_new_island_gets_new_id(self):
        t = IslandTracker()
        t.assign(islands(A, B))
        self.assertEqual(t.assign(islands(A, B, C)), [1, 2, 3])

    def test_gone_six_updates_then_back_gets_new_id(self):
        t = IslandTracker()
        t.assign(islands(A, B))
        for _ in range(6):
            t.assign(islands(A))
        self.assertEqual(t.assign(islands(A, B)), [1, 3])

    def test_gone_five_updates_then_back_keeps_id(self):
        t = IslandTracker()
        t.assign(islands(A, B))
        for _ in range(5):
            t.assign(islands(A))
        self.assertEqual(t.assign(islands(A, B)), [1, 2])

    def test_ids_never_reused_and_one_to_one(self):
        t = IslandTracker()
        t.assign(islands(A))
        # Two islands both near the old one: only one inherits its id.
        ids = t.assign(islands(shifted(A, 5, 0), shifted(A, 0, 5)))
        self.assertEqual(sorted(ids), [1, 2])
        t.assign([])
        self.assertTrue(all(i >= 1 for i in ids))

    def test_centre_field_used_when_present(self):
        t = IslandTracker()
        t.assign([dict(xyxy=A, centre=[200, 250])])
        moved = shifted(A, 0, 170)  # bbox centre 170 px away (> 150), given centre is close
        self.assertEqual(t.assign([dict(xyxy=moved, centre=[200, 300])]), [1])


if __name__ == '__main__':
    unittest.main()
