//! On-disk server log files.
//!
//! Logs are written to `$XDG_STATE_HOME/dcvr/dcvr-dashboard` (or
//! `~/.local/state/dcvr/dcvr-dashboard` when `XDG_STATE_HOME` is unset),
//! matching the old dashboard. The most recent [`MAX_LOG_FILES`] are kept.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Prefix of every server log file.
const LOG_FILE_PREFIX: &str = "server_logs_";
/// Extension of every server log file.
const LOG_FILE_EXTENSION: &str = "txt";
/// Maximum number of server log files retained on disk.
pub const MAX_LOG_FILES: usize = 10;

/// Directory that holds the dashboard's server log files.
pub fn log_dir() -> PathBuf {
    let state_home = std::env::var_os("XDG_STATE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join(".local").join("state"))
        })
        .unwrap_or_else(|| PathBuf::from(".local/state"));

    state_home.join("dcvr").join("dcvr-dashboard")
}

/// A server log file that lines can be appended to from multiple tasks.
pub struct ServerLog {
    file: Mutex<File>,
}

impl ServerLog {
    /// Create a fresh log file, rotating out old logs if needed.
    pub fn create() -> io::Result<Self> {
        let dir = log_dir();
        fs::create_dir_all(&dir)?;
        rotate_logs(&dir)?;

        let stamp = FileTimestamp::now();
        let path = dir.join(format!(
            "{LOG_FILE_PREFIX}{}.{LOG_FILE_EXTENSION}",
            stamp.filename()
        ));
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;

        Ok(Self {
            file: Mutex::new(file),
        })
    }

    /// Append one timestamped line and flush so the file is readable live.
    pub fn write_line(&self, line: &str) {
        let Ok(mut file) = self.file.lock() else {
            return;
        };
        let stamp = Timestamp::now();
        let _ = writeln!(file, "[{}] {line}", stamp.display());
        let _ = file.flush();
    }
}

/// Open the folder containing the server logs in the desktop file manager.
pub fn open_log_dir() -> Result<(), String> {
    let dir = log_dir();
    fs::create_dir_all(&dir)
        .map_err(|e| format!("Could not create log folder {}: {e}", dir.display()))?;

    let spawn = |command: &str, args: &[&str]| {
        Command::new(command)
            .args(args)
            .arg(&dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
    };

    if spawn("xdg-open", &[]).is_ok() {
        return Ok(());
    }
    if spawn("gio", &["open"]).is_ok() {
        return Ok(());
    }

    Err(format!(
        "Could not open log folder {} (is xdg-open installed?)",
        dir.display()
    ))
}

/// Delete the oldest log files until there is room for a new one.
fn rotate_logs(dir: &std::path::Path) -> io::Result<()> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| {
                        name.starts_with(LOG_FILE_PREFIX)
                            && name.ends_with(&format!(".{LOG_FILE_EXTENSION}"))
                    })
        })
        .collect();

    files.sort();
    let excess = files.len().saturating_sub(MAX_LOG_FILES - 1);
    for path in files.into_iter().take(excess) {
        let _ = fs::remove_file(path);
    }

    Ok(())
}

/// UTC timestamp used in log lines.
struct Timestamp {
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    millis: u32,
}

/// UTC timestamp used in log filenames (no characters unsuitable for paths).
struct FileTimestamp(Timestamp);

impl Timestamp {
    fn now() -> Self {
        Self::from_system_time(SystemTime::now())
    }

    fn from_system_time(time: SystemTime) -> Self {
        let duration = time.duration_since(UNIX_EPOCH).unwrap_or_default();
        let secs = duration.as_secs();
        let days = (secs / 86_400) as i64;
        let secs_of_day = secs % 86_400;
        let (year, month, day) = civil_from_days(days);

        Self {
            year,
            month,
            day,
            hour: (secs_of_day / 3_600) as u32,
            minute: ((secs_of_day % 3_600) / 60) as u32,
            second: (secs_of_day % 60) as u32,
            millis: duration.subsec_millis(),
        }
    }

    fn display(&self) -> String {
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
            self.year, self.month, self.day, self.hour, self.minute, self.second, self.millis
        )
    }
}

impl FileTimestamp {
    fn now() -> Self {
        Self(Timestamp::now())
    }

    fn filename(&self) -> String {
        self.0.display().replace(':', "-")
    }
}

/// Convert days since 1970-01-01 to a proleptic Gregorian (year, month, day).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::civil_from_days;

    #[test]
    fn converts_epoch_and_leap_day() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
    }
}
