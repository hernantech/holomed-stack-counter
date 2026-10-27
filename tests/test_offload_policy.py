import unittest


class PolicyTests(unittest.TestCase):
    def test_presets_and_independent_compute_subset(self):
        from offload.policy import FEED_IDS, normalize_policy, forwarded_feeds, profile_for
        default = normalize_policy({})
        self.assertEqual(default['mode'], 'single')
        self.assertEqual(forwarded_feeds(default), ['ptz5x'])
        self.assertEqual(default['inference_feeds'], ['ptz5x'])
        priority = normalize_policy({'mode': 'priority'}, default)
        self.assertEqual(forwarded_feeds(priority), list(FEED_IDS))
        self.assertEqual([profile_for(priority, f) for f in FEED_IDS], ['480p', 'native', '480p'])
        all_feeds = normalize_policy({'mode': 'all'}, priority)
        self.assertEqual(all_feeds['inference_feeds'], list(FEED_IDS))
        explicit = normalize_policy({'inference_feeds': []}, all_feeds)
        self.assertEqual(explicit['inference_feeds'], [])
        self.assertEqual(forwarded_feeds(explicit), list(FEED_IDS))
        changed = normalize_policy({'priority_feed': 'realsense', 'mode': 'single'}, explicit)
        self.assertEqual(changed['inference_feeds'], ['realsense'])

    def test_reject_unconfigured_unknown_and_invalid_profiles(self):
        from offload.policy import normalize_policy
        bad = [{'mode': 'bad'}, {'priority_feed': 'cam102'}, {'preview_profile': 'native'},
               {'primary_profile': '480p'}, {'inference_feeds': ['realsense']},
               {'revision': True}, {'inference_feeds': ['ptz5x', 'ptz5x']}, {'unknown': 1}]
        for update in bad:
            with self.subTest(update=update), self.assertRaises(ValueError):
                normalize_policy(update)
        with self.assertRaisesRegex(ValueError, 'configured'):
            normalize_policy({'mode': 'all'}, available={'ptz5x'})

    def test_profiles_fit_even_no_upscale_rate_bitrate(self):
        from offload.policy import profile_settings
        self.assertEqual(profile_settings('720p', 3840, 2160),
                         {'width': 1280, 'height': 720, 'fps': 10, 'bitrate': 1500000})
        self.assertEqual(profile_settings('480p', 1280, 720),
                         {'width': 852, 'height': 480, 'fps': 8, 'bitrate': 800000})
        small = profile_settings('1080p', 320, 240)
        self.assertEqual((small['width'], small['height']), (320, 240))
        portrait = profile_settings('720p', 1080, 1920)
        self.assertEqual((portrait['width'], portrait['height']), (404, 720))
        native = profile_settings('native', 3840, 2160)
        self.assertEqual(native['fps'], None)
        self.assertEqual(native['bitrate'], None)
        self.assertEqual(normalize_revision := __import__('offload.policy', fromlist=['normalize_policy']).normalize_policy({'revision': 4})['revision'], 4)


if __name__ == '__main__': unittest.main()
