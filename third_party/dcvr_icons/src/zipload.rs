//! ZIP icon packs (Steam) — port of the old try_load_zip. Plain (stored or
//! deflate) ZIPs, like Steam ships; the old code went through libarchive,
//! which also accepted other formats, but nothing in the wild relies on that.

use std::io::{Cursor, Read};

use crate::Icon;

pub fn load(data: &[u8]) -> Result<Vec<Icon>, String> {
    let cursor = Cursor::new(data);
    let mut zip = zip::ZipArchive::new(cursor).map_err(|e| format!("Cannot open ZIP: {e}"))?;

    let mut icons = Vec::new();

    for index in 0..zip.len() {
        let mut file = match zip.by_index(index) {
            Ok(file) => file,
            Err(_) => continue,
        };

        let mut buffer = Vec::with_capacity(file.size() as usize);
        if file.read_to_end(&mut buffer).is_err() {
            continue;
        }

        // Try reading the PNG; invalid entries are skipped, as before.
        if let Ok((width, height)) = crate::png_probe(&buffer) {
            icons.push(Icon { width, height, bpp: 32, png: buffer });
        }
    }

    Ok(icons)
}
