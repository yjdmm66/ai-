import os
import unittest

import cv2
import numpy as np

from label_layout import convex_mask, locate_label, render_in_label


class LabelGeometryTest(unittest.TestCase):
    def test_offset_perspective_quad_keeps_text_on_surface(self):
        quad = np.float32(((260, 175), (728, 210), (685, 608), (210, 560)))
        image = np.full((1024, 1024, 3), (71, 81, 73), dtype=np.uint8)
        truth = convex_mask(image.shape, quad)
        image[truth > 0] = (237, 231, 207)
        fit = locate_label(image)
        self.assertIsNotNone(fit)
        out, info = render_in_label(image, fit, ["春枝花房", "手绑花束 68 元", "周二暂停营业"],
                                    os.environ["QWEN_PILOT_FONT"])
        self.assertEqual(info["status"], "rendered")
        changed = np.any(image != out, axis=2)
        self.assertTrue(changed.any())
        self.assertFalse((changed & (truth == 0)).any())
        self.assertEqual(info["outside_safe_pixels"], 0)

    def test_plain_background_and_printed_box_reject(self):
        flat = np.full((1024, 1024, 3), 245, dtype=np.uint8)
        self.assertIsNone(locate_label(flat))
        image = np.full_like(flat, 48)
        cv2.rectangle(image, (260, 322), (770, 690), (241, 241, 237), -1)
        for y in (375, 465, 557, 637):
            cv2.putText(image, "CROWDED LABEL", (270, y), cv2.FONT_HERSHEY_SIMPLEX, 2,
                        (27, 27, 27), 4, cv2.LINE_AA)
        self.assertIsNone(locate_label(image))

    def test_two_equally_likely_labels_reject(self):
        image = np.full((1024, 1024, 3), 53, dtype=np.uint8)
        cv2.rectangle(image, (155, 294), (465, 704), (243, 238, 219), -1)
        cv2.rectangle(image, (559, 294), (869, 704), (243, 238, 219), -1)
        self.assertIsNone(locate_label(image))


if __name__ == "__main__":
    unittest.main()
