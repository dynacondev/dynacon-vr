//! DynaconVR dashboard: a small desktop app to control the streaming
//! server, pair headsets and tweak streaming settings over D-Bus.

mod adb;
mod dbus;
mod firewall;
mod server;
mod settings;
pub mod style;
mod ui;

use settings::Settings;
use std::time::{Duration, Instant};

use iced::{Element, Subscription, Task};

/// How long the server keeps pairing mode on after it is enabled.
const PAIRING_WINDOW: Duration = Duration::from_secs(120);
/// How often to poll for paired/connected Android devices.
const ADB_POLL_INTERVAL: Duration = Duration::from_secs(5);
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
    SetHid(bool),
    SetDebug(bool),
    SetSteamvrLh(bool),

    // System
    FixFirewall,
    FirewallChecked(bool),
    FirewallFixed,
    PollAdb,
    AdbChecked(bool, Vec<String>),
    AdbDevices(Vec<String>),

    // Housekeeping
    Tick(Instant),
    ClearLogs,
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

    pub snapshot: ServerSnapshot,
    pub settings: Settings,
    /// Local (unsaved) edits to the port field.
    pub port_buf: String,
    /// True when the settings differ from what the server has.
    pub settings_dirty: bool,
    /// True while a save is in flight.
    pub saving: bool,

    /// Pairing mode expiry, if we enabled it ourselves.
    pub pairing_expiry: Option<Instant>,

    pub adb_available: bool,
    pub adb_devices: Vec<String>,

    /// `Some(needs_setup)` once the firewall check has run.
    pub firewall: Option<bool>,
    pub firewall_busy: bool,
    /// True between "fix requested" and the follow-up check landing.
    pub firewall_fix_pending: bool,

    pub rename_target: Option<String>,
    pub rename_text: String,

    pub logs: Vec<LogLine>,
}

impl Dashboard {
    pub fn new() -> (Self, Task<Message>) {
        (
            Self {
                port_buf: Settings::default().port().to_string(),
                ..Self::default()
            },
            Task::batch([
                Task::perform(adb::probe(), |(available, devices)| {
                    Message::AdbChecked(available, devices)
                }),
                Task::perform(async { firewall::need_setup() }, Message::FirewallChecked),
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
                if self.server_status == ServerStatus::Starting {
                    self.server_status = ServerStatus::Started;
                }
                // Keep local edits while the user has unsaved changes;
                // otherwise follow the server's configuration.
                if !self.settings_dirty {
                    self.settings = Settings::from_str(&snap.json_configuration);
                    self.port_buf = self.settings.port().to_string();
                }
                if !snap.pairing_enabled {
                    self.pairing_expiry = None;
                }
                self.snapshot = *snap;
                Task::none()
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
                if let Ok(port) = self.port_buf.parse::<i64>() {
                    self.settings.set_port(port);
                }
                self.saving = true;
                let json = self.settings.to_string_pretty();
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
                self.settings_dirty = false;
                self.push_log("Settings saved.", LogKind::Internal);
                Task::none()
            }
            Message::SettingsSaved(Err(err)) => {
                self.saving = false;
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
            Message::SetHid(value) => {
                if self.settings.hid_forwarding() != value {
                    self.settings.set_hid_forwarding(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetDebug(value) => {
                if self.settings.debug_gui() != value {
                    self.settings.set_debug_gui(value);
                    self.settings_dirty = true;
                }
                Task::none()
            }
            Message::SetSteamvrLh(value) => {
                if self.settings.steamvr_lh() != value {
                    self.settings.set_steamvr_lh(value);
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
                let port = self.settings.port().max(1).min(u32::MAX as i64) as u32;
                Task::perform(
                    async move {
                        firewall::do_setup(port).await;
                    },
                    |_| Message::FirewallFixed,
                )
            }
            Message::FirewallChecked(needs_setup) => {
                let was_fixing = self.firewall_fix_pending;
                self.firewall_fix_pending = false;
                self.firewall = Some(needs_setup);
                if was_fixing {
                    if needs_setup {
                        self.push_log(
                            "The firewall setup did not complete — you can try again.",
                            LogKind::Internal,
                        );
                    } else {
                        self.push_log("Firewall rule installed.", LogKind::Internal);
                    }
                }
                Task::none()
            }
            Message::FirewallFixed => {
                self.firewall_busy = false;
                self.firewall_fix_pending = true;
                // Re-check off the UI thread: it shells out to `which`.
                Task::perform(async { firewall::need_setup() }, Message::FirewallChecked)
            }
            Message::PollAdb => Task::perform(adb::devices(), Message::AdbDevices),
            Message::AdbChecked(available, devices) => {
                self.adb_available = available;
                self.adb_devices = devices;
                Task::none()
            }
            Message::AdbDevices(devices) => {
                self.adb_devices = devices;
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
            Message::ClearLogs => {
                self.logs.clear();
                Task::none()
            }
        }
    }

    // -- view --------------------------------------------------------------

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

        // Pairing countdown.
        if self.pairing_expiry.is_some() {
            subs.push(iced::time::every(Duration::from_secs(1)).map(Message::Tick));
        }

        // Periodic ADB device poll.
        if self.adb_available {
            subs.push(iced::time::every(ADB_POLL_INTERVAL).map(|_| Message::PollAdb));
        }

        Subscription::batch(subs)
    }
}
