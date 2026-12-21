//! DynaconVR dashboard: a small desktop app to control the streaming
//! server, pair headsets and tweak streaming settings over D-Bus.

mod adb;
mod dbus;
mod firewall;
mod logs;
mod server;
mod settings;
pub mod style;
mod ui;

use settings::Settings;
use std::time::{Duration, Instant};

use iced::{Element, Subscription, Task};

use crate::firewall::FirewallStatus;

/// How long the server keeps pairing mode on after it is enabled.
const PAIRING_WINDOW: Duration = Duration::from_secs(120);
/// How often to poll for paired/connected Android devices.
const ADB_POLL_INTERVAL: Duration = Duration::from_secs(5);
/// How often to look for an externally started server while idle.
const DETECT_INTERVAL: Duration = Duration::from_secs(2);
/// Paths searched for OpenVR compatibility libraries (mirrors the
/// server's `OVR_COMPAT_SEARCH_PATH` build setting).
const OVR_COMPAT_SEARCH_PATHS: &[&str] = &[
    "/opt/xrizer",
    "/usr/local/lib/OpenComposite",
    "/usr/lib/OpenComposite",
    "/opt/OpenComposite",
    "/opt/opencomposite",
    "/opt/VapoR",
    "/usr/local/lib/VapoR",
];
/// Log lines kept in memory (and rendered).
const LOG_LIMIT: usize = 400;

/// A snapshot of the server state, mirrored over D-Bus.
#[derive(Debug, Clone, Default)]
pub struct ServerSnapshot {
    pub headset_connected: bool,
    pub session_running: bool,
    pub pin: String,
    pub pairing_enabled: bool,
    pub encryption_enabled: bool,
    pub json_configuration: String,
    pub config_files: String,
    pub steam_command: String,
    pub system_name: String,
    pub bitrate: u32,
    pub available_refresh_rates: Vec<f64>,
    pub preferred_refresh_rate: f64,
    pub speaker_channels: u32,
    pub speaker_sample_rate: u32,
    pub mic_channels: u32,
    pub mic_sample_rate: u32,
    pub hand_tracking: bool,
    pub eye_gaze: bool,
    pub face_tracking: bool,
    pub supported_codecs: Vec<String>,
    pub known_keys: Vec<(String, String, i64)>,
    pub client_tab: String,
}

/// One line of the activity log.
#[derive(Debug, Clone)]
pub struct LogLine {
    pub text: String,
    pub kind: LogKind,
}

/// Where a log line came from; used for coloring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogKind {
    /// Regular server output.
    Server,
    /// Messages produced by the dashboard itself.
    Internal,
    /// Server or dashboard errors.
    Error,
}

#[derive(Debug, Clone)]
pub enum Message {
    // Server lifecycle
    StartServer,
    StopServer,
    ServerProcessLine(String),
    ServerProcessExited(Option<i32>),
    ServerSpawnFailed(String),
    ServerLogFailed(String),
    ConnectDbus,
    DbusSnapshot(Box<ServerSnapshot>),
    DbusError(String),
    DbusDisconnected,
    DbusAttachFailed,

    // Server events
    ServerError(String),

    // Pairing
    EnablePairing,
    PairingEnabled(Result<String, String>),
    DisablePairing,
    PairingDisabled(Result<(), String>),

    // Headset
    DisconnectClient,
    ClientDisconnected(Result<(), String>),
    ConnectUsb,
    UsbConnected(u16, Result<(), String>),

    // Paired headsets
    RevokeKey(String),
    KeyRevoked(String, Result<(), String>),
    BeginRename(String, String),
    CancelRename,
    RenameTextChanged(String),
    ConfirmRename,
    KeyRenamed(String, String, Result<(), String>),

    // Settings
    SaveSettings,
    SettingsSaved(Result<(), String>),
    SetEncoder(settings::Encoder),
    SetCodec(settings::Codec),
    SetTenbit(bool),
    SetTcpOnly(bool),
    SetPort(String),
    SetHostname(String),
    SetApplication(String),
    SetOpenvr(String),
    SetOpenvrOption(settings::OpenVrOption),
    OpenVrLibs(Vec<String>),
    SetHid(bool),

    // System
    FixFirewall,
    FirewallChecked(FirewallStatus),
    FirewallFixed,
    PollAdb,
    AdbChecked(u64, bool, Vec<String>, bool),
    AdbDevices(u64, Vec<String>, bool),
    PollServerDetect,
    ServerDetected(bool),

    // Housekeeping
    Tick(Instant),
    OpenLogs,
    WindowCloseRequested,
    AppExiting,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServerStatus {
    #[default]
    Stopped,
    Starting,
    Started,
    Stopping,
    Failed,
}

/// Settings snapshot captured when a save starts, committed on success.
#[derive(Debug, Clone)]
pub struct PendingSave {
    pub settings: Settings,
    pub port: i64,
    pub port_text: String,
}

/// How the D-Bus listener should behave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum DbusMode {
    /// Wait for a server we launched ourselves: retry forever, quietly.
    #[default]
    Manage,
    /// Look for a server started elsewhere: give up after a while.
    Attach,
}

#[derive(Default)]
pub struct Dashboard {
    pub server_status: ServerStatus,
    /// True while this dashboard owns the server process.
    pub server_process_running: bool,
    /// Whether the D-Bus listener subscription should run, and in what mode.
    pub dbus_mode: DbusMode,
    pub dbus_connected: bool,

    /// True when a server (started elsewhere) owns the D-Bus name.
    pub server_detected: bool,

    pub snapshot: ServerSnapshot,
    pub settings: Settings,
    /// Local (unsaved) edits to the port field.
    pub port_buf: String,
    /// True when the settings differ from what the server has.
    pub settings_dirty: bool,
    /// True while a save is in flight.
    pub saving: bool,

    /// OpenVR compatibility libraries found on this machine.
    pub openvr_libs: Vec<String>,
    /// True while the OpenVR "Custom…" entry is selected.
    pub openvr_custom: bool,

    /// Pairing mode expiry, if we enabled it ourselves.
    pub pairing_expiry: Option<Instant>,

    pub adb_available: bool,
    pub adb_devices: Vec<String>,
    /// True when ADB has a reverse tunnel for the configured server port.
    pub usb_reverse_active: bool,
    /// True while the USB connect commands are running.
    pub usb_connecting: bool,
    /// Last USB connect error, shown until the next attempt succeeds.
    pub usb_error: Option<String>,
    /// Generation of the latest ADB poll; older poll results are ignored.
    pub adb_poll_seq: u64,
    /// True while the latest ADB poll task is still running.
    pub adb_poll_in_flight: bool,
    /// Settings save snapshot, applied when the save succeeds.
    pub pending_save: Option<PendingSave>,

    /// Firewall state, once checked (with `firewall_checked_port`).
    pub firewall: Option<FirewallStatus>,
    pub firewall_checked_port: u16,
    pub firewall_busy: bool,
    /// True between "fix requested" and the follow-up check landing.
    pub firewall_fix_pending: bool,

    pub rename_target: Option<String>,
    pub rename_text: String,

    pub logs: Vec<LogLine>,
}

impl Dashboard {
    pub fn new() -> (Self, Task<Message>) {
        let port = Settings::default().port().clamp(1, u16::MAX as i64) as u16;
        (
            Self {
                port_buf: Settings::default().port().to_string(),
                firewall_checked_port: port,
                adb_poll_seq: 1,
                adb_poll_in_flight: true,
                ..Self::default()
            },
            Task::batch([
                Task::perform(adb::probe(port), |(available, devices, reverse_active)| {
                    Message::AdbChecked(1, available, devices, reverse_active)
                }),
                Task::perform(
                    async move { firewall::check(port) },
                    Message::FirewallChecked,
                ),
                Task::perform(discover_openvr_libs(), Message::OpenVrLibs),
            ]),
        )
    }

    pub fn title(&self) -> String {
        "DynaconVR Dashboard".to_string()
    }

    // -- helpers ----------------------------------------------------------

    /// Time left in pairing mode, if the server is pairing.
    pub fn pairing_remaining(&self) -> Option<Duration> {
        self.pairing_expiry
            .map(|exp| exp.saturating_duration_since(Instant::now()))
    }

    fn usb_port(&self) -> Option<u16> {
        u16::try_from(self.settings.port())
            .ok()
            .filter(|port| *port != 0)
    }

    fn poll_adb(&mut self) -> Task<Message> {
        self.adb_poll_seq = self.adb_poll_seq.saturating_add(1);
        let seq = self.adb_poll_seq;
        match self.usb_port() {
            Some(port) => {
                self.adb_poll_in_flight = true;
                Task::perform(adb::poll(port), move |(devices, reverse_active)| {
                    Message::AdbDevices(seq, devices, reverse_active)
                })
            }
            None => {
                self.adb_poll_in_flight = false;
                self.usb_reverse_active = false;
                Task::none()
            }
        }
    }

    fn push_log(&mut self, text: impl Into<String>, kind: LogKind) {
        self.logs.push(LogLine {
            text: text.into(),
            kind,
        });
        if self.logs.len() > LOG_LIMIT {
            self.logs.drain(0..self.logs.len() - LOG_LIMIT);
        }
    }

    /// Classify raw server output for the log view.
    fn classify_log_line(line: &str) -> LogKind {
        let lower = line.to_ascii_lowercase();
        if lower.contains("error") || lower.contains("failed") || lower.contains("panic") {
            LogKind::Error
        } else {
            LogKind::Server
        }
    }

    /// Which OpenVR option matches the current setting.
    pub fn openvr_selection(&self) -> settings::OpenVrOption {
        let value = self.settings.openvr();
        if self.openvr_custom {
            return settings::OpenVrOption::Custom;
        }
        match value.as_str() {
            "" => settings::OpenVrOption::Default,
            "-" => settings::OpenVrOption::Disabled,
            path if self.openvr_libs.iter().any(|lib| lib == path) => {
                settings::OpenVrOption::Library(path.to_string())
            }
            _ => settings::OpenVrOption::Custom,
        }
    }

    // -- update -----------------------------------------------------------

    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            // -- server lifecycle ------------------------------------------
            Message::StartServer => {
                if !matches!(
                    self.server_status,
                    ServerStatus::Stopped | ServerStatus::Failed
                ) {
                    return Task::none();
                }
                self.server_status = ServerStatus::Starting;
                self.server_process_running = true;
                self.dbus_mode = DbusMode::Manage;
                self.push_log("Starting the streaming server…", LogKind::Internal);
                Task::batch([server::start_process()])
            }
            Message::StopServer => {
                if !matches!(self.server_status, ServerStatus::Started) {
                    return Task::none();
                }
                self.server_status = ServerStatus::Stopping;
                self.server_process_running = false;
                self.push_log("Stopping the server…", LogKind::Internal);
                Task::perform(server::stop_server(), |_| {
                    Message::ServerProcessExited(None)
                })
            }
            Message::ServerProcessLine(line) => {
                let line = line.trim_end_matches(['\r', '\n']).to_string();
                if line.trim().is_empty() {
                    return Task::none();
                }
                let kind = Self::classify_log_line(&line);
                self.push_log(line, kind);
                ui::snap_logs_to_bottom()
            }
            Message::ServerProcessExited(code) => {
                self.server_process_running = false;
                self.dbus_connected = false;
                self.dbus_mode = DbusMode::default();
                let note = match code {
                    Some(0) | None => {
                        self.server_status = ServerStatus::Stopped;
                        "The server stopped.".to_string()
                    }
                    Some(code) => {
                        self.server_status = ServerStatus::Failed;
                        format!("The server exited with code {code}.")
                    }
                };
                self.push_log(note, LogKind::Internal);
                Task::none()
            }
            Message::ServerSpawnFailed(err) => {
                self.server_process_running = false;
                self.server_status = ServerStatus::Failed;
                self.push_log(err, LogKind::Error);
                Task::none()
            }
            Message::ServerLogFailed(err) => {
                self.push_log(
                    format!("Could not create server log file: {err}"),
                    LogKind::Error,
                );
                Task::none()
            }
            Message::ConnectDbus => {
                if !matches!(
                    self.server_status,
                    ServerStatus::Stopped | ServerStatus::Failed
                ) || self.dbus_connected
                {
                    return Task::none();
                }
                self.server_status = ServerStatus::Starting;
                self.dbus_mode = DbusMode::Attach;
                self.push_log(
                    "Looking for a running DynaconVR server on D-Bus…",
                    LogKind::Internal,
                );
                Task::none()
            }
            Message::DbusSnapshot(snap) => {
                self.dbus_connected = true;
                self.server_detected = true;
                if self.server_status == ServerStatus::Starting {
                    self.server_status = ServerStatus::Started;
                }
                let mut tasks = Vec::new();
                let mut port_changed = false;
                // Keep local edits while the user has unsaved changes;
                // otherwise follow the server's configuration.
                if !self.settings_dirty {
                    let old_port = self.settings.port();
                    self.settings = Settings::from_str(&snap.json_configuration);
                    self.port_buf = self.settings.port().to_string();
                    port_changed = self.settings.port() != old_port;

                    // Re-derive the OpenVR entry point from the new value.
                    let value = self.settings.openvr();
                    self.openvr_custom =
                        !value.is_empty() && value != "-" && !self.openvr_libs.contains(&value);

                    // The firewall check depends on the port.
                    let port = self.settings.port().clamp(1, u16::MAX as i64) as u16;
                    if port != self.firewall_checked_port {
                        self.firewall_checked_port = port;
                        tasks.push(Task::perform(
                            async move { firewall::check(port) },
                            Message::FirewallChecked,
                        ));
                    }
                }
                if port_changed {
                    self.usb_reverse_active = false;
                    tasks.push(self.poll_adb());
                }
                if !snap.pairing_enabled {
                    self.pairing_expiry = None;
                }
                self.snapshot = *snap;
                if tasks.is_empty() {
                    Task::none()
                } else {
                    Task::batch(tasks)
                }
            }
            Message::DbusError(err) => {
                self.push_log(format!("[dbus] {err}"), LogKind::Internal);
                Task::none()
            }
            Message::DbusDisconnected => {
                self.dbus_connected = false;
                if !self.server_process_running {
                    // The server we were attached to is gone.
                    if self.server_status == ServerStatus::Started {
                        self.server_status = ServerStatus::Stopped;
                    }
                    self.push_log("Lost the connection to the server.", LogKind::Internal);
                }
                Task::none()
            }
            Message::DbusAttachFailed => {
                self.dbus_connected = false;
                if self.server_status == ServerStatus::Starting {
                    self.server_status = ServerStatus::Stopped;
                }
                self.push_log(
                    "No running DynaconVR server was found on D-Bus.",
                    LogKind::Internal,
                );
                Task::none()
            }

            // -- server events ----------------------------------------------
            Message::ServerError(err) => {
                self.push_log(format!("[server] {err}"), LogKind::Error);
                ui::snap_logs_to_bottom()
            }

            // -- pairing ---------------------------------------------------
            Message::EnablePairing => {
                if !self.dbus_connected {
                    self.push_log("Pairing needs a running server.", LogKind::Internal);
                    return Task::none();
                }
                Task::perform(
                    async {
                        let conn = zbus::Connection::session()
                            .await
                            .map_err(|e| e.to_string())?;
                        let proxy = dbus::ServerProxy::new(&conn)
                            .await
                            .map_err(|e| e.to_string())?;
                        proxy.enable_pairing(120).await.map_err(|e| e.to_string())
                    },
                    Message::PairingEnabled,
                )
            }
            Message::PairingEnabled(Ok(pin)) => {
                if pin.is_empty() {
                    // The server returns an empty pin (and does not enter
                    // pairing mode) while a session is running.
                    self.push_log(
                        "The server refused to enable pairing: end the streaming session \
                         (disconnect the headset) first.",
                        LogKind::Error,
                    );
                    return Task::none();
                }
                // Optimistic local state; the server will confirm it.
                self.snapshot.pairing_enabled = true;
                self.snapshot.pin = pin;
                self.pairing_expiry = Some(Instant::now() + PAIRING_WINDOW);
                self.push_log("Pairing mode enabled.", LogKind::Internal);
                Task::none()
            }
            Message::PairingEnabled(Err(err)) => {
                self.push_log(format!("Could not enable pairing: {err}"), LogKind::Error);
                Task::none()
            }
            Message::DisablePairing => {
                if !self.dbus_connected {
                    return Task::none();
                }
                Task::perform(
                    async {
                        let conn = zbus::Connection::session()
                            .await
                            .map_err(|e| e.to_string())?;
                        let proxy = dbus::ServerProxy::new(&conn)
                            .await
                            .map_err(|e| e.to_string())?;
                        proxy.disable_pairing().await.map_err(|e| e.to_string())
                    },
                    Message::PairingDisabled,
                )
            }
            Message::PairingDisabled(Ok(())) => {
                self.snapshot.pairing_enabled = false;
                self.snapshot.pin.clear();
                self.pairing_expiry = None;
                self.push_log("Pairing mode disabled.", LogKind::Internal);
                Task::none()
            }
            Message::PairingDisabled(Err(err)) => {
                self.push_log(format!("Could not disable pairing: {err}"), LogKind::Error);
                Task::none()
            }

            // -- headset ---------------------------------------------------
            Message::DisconnectClient => {
                if !self.dbus_connected {
                    return Task::none();
                }
                Task::perform(
                    async {
                        let conn = zbus::Connection::session()
                            .await
                            .map_err(|e| e.to_string())?;
                        let proxy = dbus::ServerProxy::new(&conn)
                            .await
                            .map_err(|e| e.to_string())?;
                        proxy.disconnect().await.map_err(|e| e.to_string())
                    },
                    Message::ClientDisconnected,
                )
            }
            Message::ClientDisconnected(Ok(())) => {
                // The server will confirm via properties; reflect it at once.
                self.snapshot.headset_connected = false;
                self.snapshot.session_running = false;
                self.push_log("Headset disconnected.", LogKind::Internal);
                Task::none()
            }
            Message::ClientDisconnected(Err(err)) => {
                self.push_log(
                    format!("Could not disconnect the headset: {err}"),
                    LogKind::Error,
                );
                Task::none()
            }
            Message::ConnectUsb => {
                if self.usb_connecting {
                    return Task::none();
                }
                let Some(serial) = self.adb_devices.first().cloned() else {
                    let msg =
                        "Cannot connect over USB: no Android device is connected.".to_string();
                    self.usb_error = Some(msg.clone());
                    self.push_log(msg, LogKind::Error);
                    return Task::none();
                };
                let Some(port) = self.usb_port() else {
                    let msg = format!(
                        "Cannot connect over USB: invalid server port {}.",
                        self.settings.port()
                    );
                    self.usb_error = Some(msg.clone());
                    self.push_log(msg, LogKind::Error);
                    return Task::none();
                };
                self.usb_connecting = true;
                self.usb_error = None;
                self.push_log(
                    format!("Connecting to the headset over USB ({serial})…"),
                    LogKind::Internal,
                );
                let pin = self.snapshot.pin.clone();
                Task::perform(
                    async move { adb::connect_usb(&serial, port, &pin).await },
                    move |result| Message::UsbConnected(port, result),
                )
            }
            Message::UsbConnected(port, result) => {
                self.usb_connecting = false;
                let current_port = self.usb_port();
                let refresh = self.poll_adb();
                match result {
                    Ok(()) => {
                        self.usb_error = None;
                        if current_port == Some(port) {
                            self.usb_reverse_active = true;
                        }
                        self.push_log(
                            format!(
                                "USB tunnel set up on port {port} and the headset client was launched."
                            ),
                            LogKind::Internal,
                        );
                    }
                    Err(err) => {
                        self.usb_error = Some(err.clone());
                        self.push_log(format!("Could not connect over USB: {err}"), LogKind::Error);
                    }
                }
                refresh
            }

            // -- paired headsets -------------------------------------------
            Message::RevokeKey(key) => {
                if !self.dbus_connected {
                    return Task::none();
                }
                let key_for_message = key.clone();
                Task::perform(
                    async move {
                        let conn = zbus::Connection::session()
                            .await
                            .map_err(|e| e.to_string())?;
                        let proxy = dbus::ServerProxy::new(&conn)
                            .await
                            .map_err(|e| e.to_string())?;
                        proxy.revoke_key(&key).await.map_err(|e| e.to_string())
                    },
                    move |res| Message::KeyRevoked(key_for_message, res),
                )
            }
            Message::KeyRevoked(key, Ok(())) => {
                self.snapshot.known_keys.retain(|(_, k, _)| *k != key);
                self.push_log("Paired headset revoked.", LogKind::Internal);
                Task::none()
            }
            Message::KeyRevoked(_, Err(err)) => {
                self.push_log(
                    format!("Could not revoke the headset: {err}"),
                    LogKind::Error,
                );
                Task::none()
            }
            Message::BeginRename(key, name) => {
                self.rename_target = Some(key);
                self.rename_text = name;
                Task::none()
            }
            Message::CancelRename => {
                self.rename_target = None;
                self.rename_text.clear();
                Task::none()
            }
            Message::RenameTextChanged(t) => {
                self.rename_text = t;
                Task::none()
            }
            Message::ConfirmRename => {
                let Some(key) = self.rename_target.clone() else {
                    return Task::none();
                };
                let name = self.rename_text.trim().to_string();
                self.rename_target = None;
                self.rename_text.clear();
                if name.is_empty() {
                    return Task::none();
                }
                let key_for_message = key.clone();
                let name_for_message = name.clone();
                Task::perform(
                    async move {
                        let conn = zbus::Connection::session()
                            .await
                            .map_err(|e| e.to_string())?;
                        let proxy = dbus::ServerProxy::new(&conn)
                            .await
                            .map_err(|e| e.to_string())?;
                        proxy
                            .rename_key(&key, &name)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    move |res| Message::KeyRenamed(key_for_message, name_for_message, res),
                )
            }
            Message::KeyRenamed(key, name, Ok(())) => {
                for (n, k, _) in &mut self.snapshot.known_keys {
                    if *k == key {
                        *n = name.clone();
                    }
                }
                Task::none()
            }
            Message::KeyRenamed(_, _, Err(err)) => {
                self.push_log(
                    format!("Could not rename the headset: {err}"),
                    LogKind::Error,
                );
                Task::none()
            }

            // -- settings --------------------------------------------------
            Message::SaveSettings => {
                if !self.dbus_connected {
                    self.push_log("Connect to the server to save settings.", LogKind::Internal);
                    return Task::none();
                }
                let Some(port) = settings::parse_port(&self.port_buf) else {
                    self.push_log(
                        "Could not save settings: the port must be a number between 1 and 65535.",
                        LogKind::Error,
                    );
                    return Task::none();
                };
                let mut settings_to_save = self.settings.clone();
                settings_to_save.set_port(port);
                self.pending_save = Some(PendingSave {
                    settings: settings_to_save.clone(),
                    port,
                    port_text: self.port_buf.clone(),
                });
                self.saving = true;
                let json = settings_to_save.to_string_pretty();
                Task::perform(
                    async move {
                        let conn = zbus::Connection::session()
                            .await
                            .map_err(|e| e.to_string())?;
                        let proxy = dbus::ServerProxy::new(&conn)
                            .await
                            .map_err(|e| e.to_string())?;
                        proxy
                            .set_json_configuration(&json)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    Message::SettingsSaved,
                )
            }
            Message::SettingsSaved(Ok(())) => {
                self.saving = false;
                let mut task = Task::none();
                let pending = self.pending_save.take();
                let mut dirty = false;
                if let Some(pending) = pending {
                    let old_port = self.settings.port();
                    self.settings.set_port(pending.port);
                    if self.settings.port() != old_port {
                        self.usb_reverse_active = false;
                        task = self.poll_adb();
                    }
                    // Keep edits made while the save was in flight.
                    dirty = self.settings != pending.settings || self.port_buf != pending.port_text;
                }
                self.settings_dirty = dirty;
                self.push_log("Settings saved.", LogKind::Internal);
                task
            }
            Message::SettingsSaved(Err(err)) => {
                self.saving = false;
                self.pending_save = None;
                self.push_log(format!("Could not save settings: {err}"), LogKind::Error);
                Task::none()
            }
            Message::SetEncoder(encoder) => {
                if self.settings.encoder() != encoder {
                    self.settings.set_encoder(encoder);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetCodec(codec) => {
                if self.settings.codec() != codec {
                    self.settings.set_codec(codec);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetTenbit(value) => {
                if self.settings.tenbit() != value {
                    self.settings.set_tenbit(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetTcpOnly(value) => {
                if self.settings.tcp_only() != value {
                    self.settings.set_tcp_only(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetPort(value) => {
                self.port_buf = value.clone();
                let changed = match value.parse::<i64>() {
                    Ok(port) => port != self.settings.port(),
                    Err(_) => true,
                };
                self.settings_dirty |= changed;
                Task::none()
            }
            Message::SetHostname(value) => {
                if self.settings.hostname() != value {
                    self.settings.set_hostname(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetApplication(value) => {
                if self.settings.application() != value {
                    self.settings.set_application(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetOpenvr(value) => {
                if self.settings.openvr() != value {
                    self.settings.set_openvr(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetOpenvrOption(option) => {
                match option {
                    settings::OpenVrOption::Custom => {
                        // Just reveal the custom entry field; the value
                        // changes when the user types into it.
                        self.openvr_custom = true;
                    }
                    settings::OpenVrOption::Default => {
                        self.openvr_custom = false;
                        if !self.settings.openvr().is_empty() {
                            self.settings.set_openvr(String::new());
                            self.settings_dirty = true;
                        }
                    }
                    settings::OpenVrOption::Disabled => {
                        self.openvr_custom = false;
                        if self.settings.openvr() != "-" {
                            self.settings.set_openvr("-".to_string());
                            self.settings_dirty = true;
                        }
                    }
                    settings::OpenVrOption::Library(path) => {
                        self.openvr_custom = false;
                        if self.settings.openvr() != path {
                            self.settings.set_openvr(path);
                            self.settings_dirty = true;
                        }
                    }
                }
                Task::none()
            }
            Message::OpenVrLibs(libs) => {
                self.openvr_libs = libs;
                // A value that matches none of the known options is shown
                // through the custom entry.
                self.openvr_custom = self.openvr_custom || {
                    let value = self.settings.openvr();
                    !value.is_empty() && value != "-" && !self.openvr_libs.contains(&value)
                };
                Task::none()
            }
            Message::SetHid(value) => {
                if self.settings.hid_forwarding() != value {
                    self.settings.set_hid_forwarding(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }

            // -- system ----------------------------------------------------
            Message::FixFirewall => {
                if self.firewall_busy {
                    return Task::none();
                }
                self.firewall_busy = true;
                let port = self.settings.port().clamp(1, u32::MAX as i64) as u32;
                Task::perform(
                    async move {
                        firewall::do_setup(port).await;
                    },
                    |_| Message::FirewallFixed,
                )
            }
            Message::FirewallChecked(status) => {
                let was_fixing = self.firewall_fix_pending;
                self.firewall_fix_pending = false;
                self.firewall = Some(status);
                if was_fixing {
                    match status {
                        FirewallStatus::NeedsSetup => self.push_log(
                            "The firewall setup did not complete — you can try again.",
                            LogKind::Internal,
                        ),
                        _ => self.push_log("Firewall rule installed.", LogKind::Internal),
                    }
                }
                Task::none()
            }
            Message::FirewallFixed => {
                self.firewall_busy = false;
                self.firewall_fix_pending = true;
                // Re-check off the UI thread: it reads firewall files.
                let port = self.settings.port().clamp(1, u16::MAX as i64) as u16;
                self.firewall_checked_port = port;
                Task::perform(
                    async move { firewall::check(port) },
                    Message::FirewallChecked,
                )
            }
            Message::PollAdb => {
                if self.usb_connecting || self.adb_poll_in_flight {
                    Task::none()
                } else {
                    self.poll_adb()
                }
            }
            Message::AdbChecked(seq, available, devices, reverse_active) => {
                // Availability is independent of the poll generation.
                self.adb_available = available;
                if seq != self.adb_poll_seq {
                    return Task::none();
                }
                self.adb_poll_in_flight = false;
                self.adb_devices = devices;
                self.usb_reverse_active = reverse_active;
                Task::none()
            }
            Message::AdbDevices(seq, devices, reverse_active) => {
                if seq != self.adb_poll_seq {
                    return Task::none();
                }
                self.adb_poll_in_flight = false;
                self.adb_devices = devices;
                self.usb_reverse_active = reverse_active;
                Task::none()
            }
            Message::PollServerDetect => {
                Task::perform(dbus::service_running(), Message::ServerDetected)
            }
            Message::ServerDetected(detected) => {
                self.server_detected = detected;
                Task::none()
            }

            // -- housekeeping ----------------------------------------------
            Message::Tick(now) => {
                // Expire pairing mode locally if the window has passed;
                // a snapshot from the server will confirm either way.
                if let Some(expiry) = self.pairing_expiry
                    && now >= expiry
                {
                    self.pairing_expiry = None;
                    if self.snapshot.pairing_enabled {
                        self.snapshot.pairing_enabled = false;
                        self.snapshot.pin.clear();
                        self.push_log("Pairing window closed.", LogKind::Internal);
                    }
                }
                Task::none()
            }
            Message::OpenLogs => {
                if let Err(err) = logs::open_log_dir() {
                    self.push_log(err, LogKind::Error);
                }
                Task::none()
            }
            Message::WindowCloseRequested => {
                // Stop the running server (if any) before leaving.
                Task::perform(server::stop_server(), |_| Message::AppExiting)
            }
            Message::AppExiting => iced::exit(),
        }
    }
    // -- view ----------------------------------------------------

    pub fn view(&self) -> Element<'_, Message> {
        ui::view(self)
    }

    // -- subscriptions -----------------------------------------------------

    pub fn subscription(&self) -> Subscription<Message> {
        let mut subs = Vec::new();

        // D-Bus listener while a server is (or should soon be) running.
        let listening = match self.server_status {
            ServerStatus::Stopped | ServerStatus::Failed => self.dbus_connected,
            ServerStatus::Starting | ServerStatus::Started | ServerStatus::Stopping => true,
        };
        if listening {
            subs.push(Subscription::run_with(self.dbus_mode, server::dbus_events));
        }

        // Watch for a server started elsewhere while we are idle, so the
        // main button can offer connecting to it.
        if !self.dbus_connected
            && matches!(
                self.server_status,
                ServerStatus::Stopped | ServerStatus::Failed
            )
        {
            subs.push(iced::time::every(DETECT_INTERVAL).map(|_| Message::PollServerDetect));
        }

        // Pairing countdown.
        if self.pairing_expiry.is_some() {
            subs.push(iced::time::every(Duration::from_secs(1)).map(Message::Tick));
        }

        // Periodic ADB device poll.
        if self.adb_available {
            subs.push(iced::time::every(ADB_POLL_INTERVAL).map(|_| Message::PollAdb));
        }

        // Stop the server cleanly when the user closes the window.
        subs.push(iced::event::listen_with(
            |event, _status, _window| match event {
                iced::Event::Window(iced::window::Event::CloseRequested) => {
                    Some(Message::WindowCloseRequested)
                }
                _ => None,
            },
        ));

        Subscription::batch(subs)
    }
}

/// Find the OpenVR compatibility libraries installed on this machine.
async fn discover_openvr_libs() -> Vec<String> {
    OVR_COMPAT_SEARCH_PATHS
        .iter()
        .filter(|path| std::path::Path::new(path).exists())
        .map(|path| path.to_string())
        .collect()
}
