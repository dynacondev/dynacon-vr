//! ICO parsing — a faithful port of the previous C++ implementation in
//! common/utils/load_icon.cpp (try_load_ico), quirks included: 16bpp frames
//! are palette-indexed, 32bpp frames ignore the AND mask, and a malformed
//! frame can abandon the whole file with an empty result (the old `return {}`
//! paths) rather than an error.

use std::io::Cursor;

use crate::Icon;

/// Byte reader over a span, mirroring the C++ `read<T>` helpers.
struct Reader<'a> {
    buf: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        if len > self.buf.len() {
            return Err("File truncated".to_string());
        }
        let (head, tail) = self.buf.split_at(len);
        self.buf = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// The C++ `rowstride` (4-byte aligned scanline width), with its
/// static_asserts preserved as tests below.
fn rowstride(width: usize, bpp: usize) -> usize {
    let words_per_line = (width * bpp + 31) / 32;
    words_per_line * 4
}

const ICO_PNG_MAGIC: u32 = 0x474e5089;

pub fn load(data: &[u8]) -> Result<Vec<Icon>, String> {
    let mut header = Reader::new(data);

    let reserved = header.u16()?;
    let resource_type = header.u16()?;
    let icon_count = header.u16()?;

    if reserved != 0 || resource_type != 1 {
        return Err("Cannot read icon".to_string());
    }

    let mut icons = Vec::new();

    for _ in 0..icon_count {
        let _width_field = header.u8()?;
        let _height_field = header.u8()?;
        let _num_colors = header.u8()?;
        let entry_reserved = header.u8()?;
        let planes = header.u16()?;
        let entry_bpp = header.u16()?;
        let size = header.u32()? as usize;
        let offset = header.u32()? as usize;

        if offset + size > data.len() {
            return Err("Cannot read icon".to_string());
        }

        if entry_reserved != 0 {
            return Err("Cannot read icon".to_string());
        }
        if planes != 0 && planes != 1 {
            return Err("Cannot read icon".to_string());
        }

        let entry = &data[offset..offset + size];
        let mut entry_reader = Reader::new(entry);

        let magic = entry_reader.u32()?;

        if magic == ICO_PNG_MAGIC {
            // PNG file; the magic was consumed but belongs to the payload.
            let png_data = entry;

            // Validate fully, like the old png_image_begin/finish_read pair;
            // an invalid PNG skips this entry (old code: continue).
            let (width, height) = match crate::png_probe(png_data) {
                Ok(dims) => dims,
                Err(_) => continue,
            };

            icons.push(Icon {
                width,
                height,
                bpp: entry_bpp as u32,
                png: png_data.to_vec(),
            });
        } else if magic == 40 {
            // BITMAPINFOHEADER.
            let width = entry_reader.u32()? as usize;
            let height = entry_reader.u32()? as usize;
            let dib_planes = entry_reader.u16()?;
            let bpp = entry_reader.u16()? as usize;
            let compression = entry_reader.u32()?;
            let _image_size = entry_reader.u32()?;
            let _x_res = entry_reader.u32()?;
            let _y_res = entry_reader.u32()?;
            let mut used_colors = entry_reader.u32()? as usize;
            let _important_colors = entry_reader.u32()?;

            if dib_planes != 1 || compression != 0 {
                return Ok(Vec::new());
            }

            if bpp != 1 && bpp != 4 && bpp != 8 && bpp != 16 && bpp != 24 && bpp != 32 {
                return Ok(Vec::new());
            }

            let w = width;
            let h = height / 2;

            // BGRX palette for the indexed formats.
            let mut palette: &[u8] = &[];
            if bpp <= 16 {
                if used_colors == 0 {
                    used_colors = 1 << bpp;
                }
                palette = entry_reader.take(used_colors * 4)?;
            }

            let xor_stride = rowstride(w, bpp);
            let and_stride = rowstride(w, 1);
            let dst_stride = 4 * w;

            let xor_map = entry_reader.take(xor_stride * h)?;
            let and_map = entry_reader.take(and_stride * h)?;

            let mut rgba = vec![0u8; h * dst_stride];

            for y in 0..h {
                let src_xor_row = &xor_map[xor_stride * y..];
                let src_and_row = &and_map[and_stride * y..];
                let dst_row = &mut rgba[dst_stride * (h - 1 - y)..];

                match bpp {
                    1 | 4 | 8 | 16 => {
                        for x in 0..w {
                            let colour = match bpp {
                                1 => ((src_xor_row[x / 8] >> (7 - (x % 8))) & 0x1) as usize,
                                4 => ((src_xor_row[x / 2] >> (4 - 4 * (x % 2))) & 0xf) as usize,
                                8 => src_xor_row[x] as usize,
                                // The old code treats 16bpp as palette-indexed.
                                16 => ((src_xor_row[2 * x + 1] as usize) << 8) | src_xor_row[2 * x] as usize,
                                _ => unreachable!(),
                            };
                            if colour >= used_colors {
                                return Ok(Vec::new());
                            }

                            let b = palette[4 * colour + 0];
                            let g = palette[4 * colour + 1];
                            let r = palette[4 * colour + 2];

                            // 0: opaque => 0xff, 1: transparent => 0
                            let a = if src_and_row[x / 8] & (1 << (7 - x % 8)) != 0 { 0 } else { 0xff };

                            dst_row[4 * x + 0] = r;
                            dst_row[4 * x + 1] = g;
                            dst_row[4 * x + 2] = b;
                            dst_row[4 * x + 3] = a;
                        }
                    }
                    24 => {
                        for x in 0..w {
                            let b = src_xor_row[3 * x + 0];
                            let g = src_xor_row[3 * x + 1];
                            let r = src_xor_row[3 * x + 2];
                            let a = if src_and_row[x / 8] & (1 << (7 - x % 8)) != 0 { 0 } else { 0xff };
                            dst_row[4 * x + 0] = r;
                            dst_row[4 * x + 1] = g;
                            dst_row[4 * x + 2] = b;
                            dst_row[4 * x + 3] = a;
                        }
                    }
                    32 => {
                        // Straight copy; alpha comes from the frame itself
                        // (the AND mask is read but not applied, as before).
                        for x in 0..w {
                            let b = src_xor_row[4 * x + 0];
                            let g = src_xor_row[4 * x + 1];
                            let r = src_xor_row[4 * x + 2];
                            let a = src_xor_row[4 * x + 3];
                            dst_row[4 * x + 0] = r;
                            dst_row[4 * x + 1] = g;
                            dst_row[4 * x + 2] = b;
                            dst_row[4 * x + 3] = a;
                        }
                    }
                    _ => unreachable!(),
                }
            }

            let png = crate::encode_png_rgba(w as u32, h as u32, &rgba)?;
            icons.push(Icon {
                width: w as u32,
                height: h as u32,
                bpp: bpp as u32,
                png,
            });
        }
        // Any other magic: skip the entry silently, like the old code.
    }

    Ok(icons)
}

#[cfg(test)]
mod tests {
    use super::rowstride;

    // The static_asserts from the old C++ code.
    #[test]
    fn rowstrides_match_the_old_impl() {
        assert_eq!(rowstride(1, 1), 4);
        assert_eq!(rowstride(8, 1), 4);
        assert_eq!(rowstride(16, 1), 4);
        assert_eq!(rowstride(32, 1), 4);
        assert_eq!(rowstride(33, 1), 8);
        assert_eq!(rowstride(1, 4), 4);
        assert_eq!(rowstride(8, 4), 4);
        assert_eq!(rowstride(16, 4), 8);
        assert_eq!(rowstride(32, 4), 16);
        assert_eq!(rowstride(33, 4), 20);
        assert_eq!(rowstride(1, 8), 4);
        assert_eq!(rowstride(8, 8), 8);
        assert_eq!(rowstride(16, 8), 16);
        assert_eq!(rowstride(32, 8), 32);
        assert_eq!(rowstride(33, 8), 36);
        assert_eq!(rowstride(1, 24), 4);
        assert_eq!(rowstride(8, 24), 24);
        assert_eq!(rowstride(16, 24), 48);
        assert_eq!(rowstride(32, 24), 96);
        assert_eq!(rowstride(33, 24), 100);
        assert_eq!(rowstride(1, 32), 4);
        assert_eq!(rowstride(8, 32), 32);
        assert_eq!(rowstride(16, 32), 64);
        assert_eq!(rowstride(32, 32), 128);
        assert_eq!(rowstride(33, 32), 132);
    }
}
