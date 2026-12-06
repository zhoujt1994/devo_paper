#!/usr/bin/env python
"""Rewrite every embedded image of a PDF as 8-bit RGB (the transparency mask is kept).

The PDF backend of matplotlib stores a rasterized layer with at most 256 distinct colours as an indexed
(palette) image. Adobe Illustrator often opens such images without their colours; a plain RGB image does
not have this problem. Requires PyMuPDF (`fitz`).

    python pdf_images_to_rgb.py in.pdf [out.pdf]      # default out = in_rgb.pdf; out = in.pdf converts in place
"""
import io
import os
import re
import sys

import fitz
import numpy as np
from PIL import Image


def convert(src, dst=None):
    src = str(src); dst = None if dst is None else str(dst)
    inplace = (dst == src); dst = dst or re.sub(r'\.pdf$', '_rgb.pdf', src); doc = fitz.open(src); n = 0
    for page in doc:
        for img in page.get_images(full=True):
            xref, smask = img[0], img[1]
            pix = fitz.Pixmap(doc, xref)
            if pix.colorspace is None:                 # a mask
                continue
            if pix.colorspace.n != 3 or pix.alpha:
                pix = fitz.Pixmap(fitz.csRGB, fitz.Pixmap(pix, 0) if pix.alpha else pix)
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
            if smask:                                  # keep the soft mask as a straight alpha channel
                m = fitz.Pixmap(doc, smask)
                a = np.frombuffer(m.samples, np.uint8).reshape(m.height, m.width, m.n)[:, :, 0]
                im = Image.fromarray(np.dstack([rgb, a]), 'RGBA')
            else:
                im = Image.fromarray(rgb, 'RGB')
            buf = io.BytesIO(); im.save(buf, format='PNG'); page.replace_image(xref, stream=buf.getvalue()); n += 1
    if inplace:
        tmp = src + '.tmp_rgb'; doc.save(tmp, garbage=4, deflate=True); doc.close(); os.replace(tmp, src)
    else:
        doc.save(dst, garbage=4, deflate=True)
    return dst, n


if __name__ == '__main__':
    o, n = convert(*sys.argv[1:3])
    print(o, '|', n, 'images rewritten')
