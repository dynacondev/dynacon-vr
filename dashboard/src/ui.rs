//! Layout and widgets for the dashboard.
//!
//! The UI is a single scrollable page of clearly separated cards: server
//! control, headset status, pairing, streaming settings, system info and
//! the activity log. Every stateful control reflects (and drives) the
//! state in [`crate::Dashboard`].

use crate::style::{self, ButtonKind};
use crate::{Dashboard, LogKind, Message, ServerStatus, settings};
use iced::{
    Alignment, Color, Element, Font, Length, Pixels,
    widget::{
        Button, Column, Container, Id, Row, button, checkbox, container, operation, pick_list,
        scrollable, space, text, text_input,
    },
};

/// Spacing between cards on the page.
const PAGE_GAP: f32 = 18.0;
/// Spacing between rows inside a card.
const CARD_GAP: f32 = 12.0;
/// Width of the label column in setting rows.
const LABEL_WIDTH: f32 = 190.0;

/// Id of the log console scrollable, used for auto-scrolling.
fn logs_scroll_id() -> Id {
    Id::new("logs")
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

/// The dashboard page.
pub fn view(d: &Dashboard) -> Element<'_, Message> {
    let content = Column::new()
        .spacing(PAGE_GAP)
        .push(header())
        .push(server_card(d))
        .push(headset_card(d))
        .push(pairing_card(d))
        .push(settings_card(d))
        .push(system_card(d))
        .push(logs_card(d));

    // Cap the page width and give it breathing room on both sides.
    let page = container(content)
        .width(Length::Fill)
        .max_width(Pixels(880.0))
        .padding([28, 26]);

    // Center the page horizontally, whatever the window width.
    let centered = container(page).center_x(Length::Fill).width(Length::Fill);

    container(
        scrollable(centered)
            .height(Length::Fill)
            .width(Length::Fill),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

/// Application header: an accent mark plus the app name.
fn header() -> Element<'static, Message> {
    Row::new()
        .align_y(Alignment::Center)
        .spacing(12)
        .push(
            container(
                container(text("VR").size(11).font(style::BOLD).color(Color::WHITE))
                    .padding([4, 6])
                    .style(style::accent_mark),
            )
            .padding(3)
            .style(style::accent_mark_outer),
        )
        .push(
            text("DynaconVR")
                .size(26)
                .font(style::BOLD)
                .color(style::TEXT),
        )
        .push(text("dashboard").size(13).color(style::FAINT))
        .into()
}

// ---------------------------------------------------------------------------
// Cards
// ---------------------------------------------------------------------------

/// Card frame: title row (with optional right-hand element) above a body.
fn card_section<'a>(
    title: &'a str,
    title_right: Option<Element<'a, Message>>,
    body: Column<'a, Message>,
) -> Container<'a, Message> {
    let mut title_row = Row::new()
        .align_y(Alignment::Center)
        .spacing(10)
        .push(text(title).size(16).font(style::BOLD).color(style::TEXT))
        .push(space().width(Length::Fill));

    if let Some(right) = title_right {
        title_row = title_row.push(right);
    }

    let col = Column::new().spacing(CARD_GAP).push(title_row).push(body);

    container(col)
        .padding(18)
        .width(Length::Fill)
        .style(style::card)
}

/// Server control card.
fn server_card(d: &Dashboard) -> Element<'_, Message> {
    let (pill_label, pill_bg, pill_fg) = match d.server_status {
        ServerStatus::Started => ("Running", style::GREEN_TINT, style::GREEN),
        ServerStatus::Starting => ("Starting…", style::AMBER_TINT, style::AMBER),
        ServerStatus::Stopping => ("Stopping…", style::AMBER_TINT, style::AMBER),
        ServerStatus::Failed => ("Failed", style::RED_TINT, style::RED),
        ServerStatus::Stopped => ("Stopped", style::GRAY_TINT, style::MUTED),
    };
    let title_right: Option<Element<'_, Message>> =
        Some(status_pill(pill_label, pill_bg, pill_fg).into());

    let mut body = Column::new().spacing(CARD_GAP);

    let description = match d.server_status {
        ServerStatus::Stopped if d.server_detected => {
            "A DynaconVR server is already running on this machine.".to_string()
        }
        ServerStatus::Stopped => "The streaming server is not running.".to_string(),
        ServerStatus::Starting => {
            "Launching the server and connecting to it over D-Bus…".to_string()
        }
        ServerStatus::Started => {
            if d.server_process_running {
                "The server is up; this dashboard is managing it.".to_string()
            } else {
                "Connected to a server started outside this dashboard.".to_string()
            }
        }
        ServerStatus::Stopping => "Asking the server to quit…".to_string(),
        ServerStatus::Failed => {
            "The server did not start or exited unexpectedly — check the activity log below."
                .to_string()
        }
    };
    body = body.push(text(description).size(13).color(style::MUTED));

    // The main control adapts to the current state: start when idle,
    // connect when a server is already running, stop while running.
    let (label, kind, msg): (&str, ButtonKind, Option<Message>) = match d.server_status {
        ServerStatus::Starting | ServerStatus::Stopping => (
            if d.server_status == ServerStatus::Starting {
                "Starting…"
            } else {
                "Stopping…"
            },
            ButtonKind::Outline,
            None,
        ),
        ServerStatus::Started => ("Stop server", ButtonKind::Danger, Some(Message::StopServer)),
        ServerStatus::Stopped | ServerStatus::Failed if d.server_detected => {
            ("Connect", ButtonKind::Primary, Some(Message::ConnectDbus))
        }
        ServerStatus::Stopped | ServerStatus::Failed => (
            "Start server",
            ButtonKind::Success,
            Some(Message::StartServer),
        ),
    };

    let mut main_btn = button(
        text(label)
            .size(15)
            .font(style::BOLD)
            .color(button_text_color(kind)),
    )
    .padding([10, 26])
    .style(move |theme, status| style::button_style(kind, theme, status));
    if let Some(msg) = msg {
        main_btn = main_btn.on_press(msg);
    }

    let controls = Row::new()
        .spacing(12)
        .align_y(Alignment::Center)
        .push(main_btn);
    body = body.push(controls);

    if d.server_status == ServerStatus::Failed {
        body = body.push(
            text("If this keeps happening, launch the server from a terminal to see more output.")
                .size(12)
                .color(style::FAINT),
        );
    }

    card_section("Server", title_right, body).into()
}

/// Headset status card.
fn headset_card(d: &Dashboard) -> Element<'_, Message> {
    let connected = d.snapshot.headset_connected;

    let title_right: Option<Element<'_, Message>> = Some(if connected {
        status_pill("Connected", style::GREEN_TINT, style::GREEN).into()
    } else {
        status_pill("Not connected", style::GRAY_TINT, style::MUTED).into()
    });

    let mut body = Column::new().spacing(CARD_GAP);

    if connected {
        let mut info = Column::new().spacing(4);

        let name = if d.snapshot.system_name.is_empty() {
            "Headset".to_string()
        } else {
            d.snapshot.system_name.clone()
        };
        info = info.push(text(name).size(18).font(style::BOLD).color(style::TEXT));

        let (session_color, session_text) = if d.snapshot.session_running {
            (style::GREEN, "Streaming session active")
        } else {
            (style::MUTED, "Connected, no active session")
        };
        info = info.push(text(session_text).size(12).color(session_color));

        if !d.snapshot.steam_command.is_empty() {
            info = info.push(
                text(format!("Launch command: {}", d.snapshot.steam_command))
                    .size(12)
                    .color(style::FAINT),
            );
        }
        body = body.push(info);

        // Live stream stats.
        let mut stats = Row::new().spacing(8);
        let mut stat_count = 0;

        if d.snapshot.bitrate > 0 {
            stats = stats.push(stat_box(
                "Bitrate",
                format!("{:.1} Mbps", d.snapshot.bitrate as f64 / 1_000_000.0),
            ));
            stat_count += 1;
        }
        if d.snapshot.preferred_refresh_rate > 0.0 {
            stats = stats.push(stat_box(
                "Refresh rate",
                format!("{} Hz", trimmed_rate(d.snapshot.preferred_refresh_rate)),
            ));
            stat_count += 1;
        }
        if !d.snapshot.supported_codecs.is_empty() {
            stats = stats.push(stat_box("Codecs", d.snapshot.supported_codecs.join(", ")));
            stat_count += 1;
        }
        let features = [
            (d.snapshot.hand_tracking, "Hand tracking"),
            (d.snapshot.eye_gaze, "Eye gaze"),
            (d.snapshot.face_tracking, "Face tracking"),
        ];
        let enabled: Vec<&str> = features.iter().filter(|f| f.0).map(|f| f.1).collect();
        if !enabled.is_empty() {
            stats = stats.push(stat_box("Tracking", enabled.join(", ")));
            stat_count += 1;
        }
        if stat_count > 0 {
            body = body.push(stats);
        }

        body = body.push(Row::new().push(small_button(
            "Disconnect headset",
            Some(Message::DisconnectClient),
            ButtonKind::DangerOutline,
        )));
    } else {
        body = body.push(
            text("No headset is connected. Start the server, then pair your headset below.")
                .size(13)
                .color(style::MUTED),
        );
    }

    // USB connection: available whenever ADB sees an online device,
    // independent of the current headset or server state.
    let usb_available = !d.adb_devices.is_empty();
    if d.usb_connecting || usb_available || d.usb_reverse_active {
        let mut usb_row = Row::new().spacing(10).align_y(Alignment::Center);
        if d.usb_connecting {
            usb_row = usb_row.push(small_button("Connecting…", None, ButtonKind::Outline));
        } else if usb_available {
            usb_row = usb_row.push(small_button(
                "Connect via USB",
                Some(Message::ConnectUsb),
                ButtonKind::Primary,
            ));
        }
        if d.usb_reverse_active && !d.usb_connecting {
            usb_row = usb_row.push(status_pill(
                "Connected via USB",
                style::GREEN_TINT,
                style::GREEN,
            ));
        }
        body = body.push(usb_row);
    }
    if let Some(err) = &d.usb_error {
        body = body.push(
            text(format!("USB connection failed: {err}"))
                .size(12)
                .color(style::RED),
        );
    }

    card_section("Headset", title_right, body).into()
}

/// Pairing card: PIN flow plus the list of paired headsets.
fn pairing_card(d: &Dashboard) -> Element<'_, Message> {
    let pairing = d.snapshot.pairing_enabled;

    let title_right: Option<Element<'_, Message>> = Some(if pairing {
        status_pill("Pairing enabled", style::GREEN_TINT, style::GREEN).into()
    } else {
        status_pill("Pairing off", style::GRAY_TINT, style::MUTED).into()
    });

    let mut body = Column::new().spacing(CARD_GAP);

    if pairing {
        let mut pairing_col = Column::new().spacing(8);

        pairing_col = pairing_col.push(
            text("Enter this PIN on your headset to pair it:")
                .size(13)
                .color(style::MUTED),
        );

        let pin_display = if d.snapshot.pin.is_empty() {
            "···".to_string()
        } else {
            d.snapshot.pin.chars().fold(String::new(), |mut acc, c| {
                if !acc.is_empty() {
                    acc.push(' ');
                }
                acc.push(c);
                acc
            })
        };

        pairing_col = pairing_col.push(
            container(
                text(pin_display)
                    .size(28)
                    .font(style::MONO_BOLD)
                    .color(style::TEXT),
            )
            .padding([10, 18])
            .style(style::pin_box),
        );

        let mut footer = Row::new().spacing(10).align_y(Alignment::Center);
        if let Some(remaining) = d.pairing_remaining() {
            footer = footer.push(
                text(format!("expires in {}", format_duration(remaining)))
                    .size(12)
                    .color(style::FAINT),
            );
        }
        footer = footer.push(space().width(Length::Fill));
        footer = footer.push(small_button(
            "Cancel pairing",
            Some(Message::DisablePairing),
            ButtonKind::DangerOutline,
        ));
        pairing_col = pairing_col.push(footer);

        body = body.push(pairing_col);
    } else {
        body = body.push(
            text("Pair a new headset by opening the DynaconVR client on it and entering the PIN shown here.")
                .size(13)
                .color(style::MUTED),
        );

        // The server refuses to pair while a session is active.
        let session_active = d.snapshot.session_running;
        let can_pair = d.dbus_connected && !session_active;
        let enable_msg = if can_pair {
            Some(Message::EnablePairing)
        } else {
            None
        };
        body = body.push(Row::new().push(small_button(
            "Enable pairing",
            enable_msg,
            ButtonKind::Primary,
        )));
        if !d.dbus_connected {
            body = body.push(
                text("The server must be running to pair.")
                    .size(12)
                    .color(style::FAINT),
            );
        } else if session_active {
            body = body.push(
                text("Pairing is unavailable while a session is active — disconnect the headset first.")
                    .size(12)
                    .color(style::FAINT),
            );
        }
    }

    // Paired headsets.
    body = body.push(
        text("Paired headsets")
            .size(13)
            .font(style::BOLD)
            .color(style::MUTED),
    );

    if d.snapshot.known_keys.is_empty() {
        body = body.push(
            text("No headsets have been paired yet.")
                .size(12)
                .color(style::FAINT),
        );
    } else {
        for (name, key, _ts) in &d.snapshot.known_keys {
            body = body.push(device_row(d, name.clone(), key.clone()));
        }
    }

    card_section("Pairing", title_right, body).into()
}

/// One row of the paired-headsets list.
fn device_row(d: &Dashboard, name: String, key: String) -> Element<'_, Message> {
    let renaming = d.rename_target.as_deref() == Some(key.as_str());

    let label = if name.is_empty() {
        "Unnamed headset".to_string()
    } else {
        name.clone()
    };
    let key_hint = if key.len() > 12 {
        format!("{}…", &key[..12])
    } else {
        key.clone()
    };

    let mut actions = Row::new().spacing(8).align_y(Alignment::Center);
    let info;

    if renaming {
        info = Column::new().spacing(6).push(
            text_input("New name", &d.rename_text)
                .size(13)
                .on_input(Message::RenameTextChanged)
                .on_submit(Message::ConfirmRename)
                .style(style::input_style)
                .width(Length::Fill),
        );
        actions = actions
            .push(small_button(
                "Save",
                Some(Message::ConfirmRename),
                ButtonKind::Primary,
            ))
            .push(small_button(
                "Cancel",
                Some(Message::CancelRename),
                ButtonKind::Ghost,
            ));
    } else {
        info = Column::new()
            .spacing(2)
            .push(text(label).size(14).color(style::TEXT))
            .push(
                text(key_hint)
                    .size(11)
                    .font(style::MONO)
                    .color(style::FAINT),
            );
        actions = actions
            .push(small_button(
                "Rename",
                Some(Message::BeginRename(key.clone(), name)),
                ButtonKind::Outline,
            ))
            .push(small_button(
                "Revoke",
                Some(Message::RevokeKey(key)),
                ButtonKind::DangerOutline,
            ));
    }

    let body_row = Row::new()
        .spacing(12)
        .align_y(Alignment::Center)
        .push(container(info).width(Length::Fill).padding([2, 0]))
        .push(actions);

    container(body_row)
        .padding([8, 10])
        .width(Length::Fill)
        .style(style::stat_box)
        .into()
}

/// Streaming settings card.
fn settings_card(d: &Dashboard) -> Element<'_, Message> {
    let title_right: Option<Element<'_, Message>> = if d.saving {
        Some(status_pill("Saving…", style::AMBER_TINT, style::AMBER).into())
    } else if d.settings_dirty {
        Some(status_pill("Unsaved changes", style::AMBER_TINT, style::AMBER).into())
    } else {
        None
    };

    let mut body = Column::new().spacing(10);

    body = body.push(setting_row(
        "Encoder",
        pick_list(
            vec![
                settings::Encoder::Auto,
                settings::Encoder::Nvenc,
                settings::Encoder::Vaapi,
                settings::Encoder::X264,
                settings::Encoder::Vulkan,
            ],
            Some(d.settings.encoder()),
            Message::SetEncoder,
        )
        .width(Length::Fixed(180.0))
        .style(style::pick_list_style),
    ));

    body = body.push(setting_row(
        "Codec",
        pick_list(
            d.settings.allowed_codecs(),
            Some(d.settings.codec()),
            Message::SetCodec,
        )
        .width(Length::Fixed(180.0))
        .style(style::pick_list_style),
    ));

    // 10-bit is only meaningful for codecs that support it.
    let can_tenbit = d.settings.can10bit();
    let tenbit_label = if can_tenbit {
        "10-bit color"
    } else {
        "Needs H.265 or AV1"
    };
    let tenbit = checkbox(d.settings.tenbit())
        .label(tenbit_label)
        .size(16.0)
        .on_toggle_maybe(if can_tenbit {
            Some(Message::SetTenbit)
        } else {
            None
        })
        .style(style::checkbox_style);
    body = body.push(setting_row("Color depth", tenbit));

    body = body.push(setting_row(
        "Transport",
        checkbox(d.settings.tcp_only())
            .label("TCP only")
            .size(16.0)
            .on_toggle(Message::SetTcpOnly)
            .style(style::checkbox_style),
    ));

    body = body.push(setting_row(
        "Port",
        text_input("", &d.port_buf)
            .size(13)
            .on_input(Message::SetPort)
            .style(style::input_style)
            .width(Length::Fixed(120.0)),
    ));

    body = body.push(setting_row(
        "Hostname",
        text_input("Optional override", &d.settings.hostname())
            .size(13)
            .on_input(Message::SetHostname)
            .style(style::input_style)
            .width(Length::Fill),
    ));

    body = body.push(setting_row(
        "Application",
        text_input("e.g. steam", &d.settings.application())
            .size(13)
            .on_input(Message::SetApplication)
            .style(style::input_style)
            .width(Length::Fill),
    ));

    // OpenVR compatibility library: the default (auto-detected) one, an
    // installed library, a custom path, or none at all.
    let mut openvr_options: Vec<settings::OpenVrOption> = vec![settings::OpenVrOption::Default];
    openvr_options.extend(
        d.openvr_libs
            .iter()
            .cloned()
            .map(settings::OpenVrOption::Library),
    );
    openvr_options.push(settings::OpenVrOption::Custom);
    openvr_options.push(settings::OpenVrOption::Disabled);

    let openvr_value = d.settings.openvr();
    let value_hint = match openvr_value.as_str() {
        "" => "Auto-detected by the server".to_string(),
        "-" => "OpenVR compatibility disabled".to_string(),
        path => format!("→ {path}"),
    };

    let mut openvr_control = Column::new().spacing(6).push(
        pick_list(
            openvr_options,
            Some(d.openvr_selection()),
            Message::SetOpenvrOption,
        )
        .width(Length::Fixed(240.0))
        .style(style::pick_list_style),
    );
    if d.openvr_custom {
        openvr_control = openvr_control.push(
            text_input(
                "Library path, excluding bin/linux64/vrclient.so",
                &openvr_value,
            )
            .size(13)
            .on_input(Message::SetOpenvr)
            .style(style::input_style)
            .width(Length::Fill),
        );
    }
    openvr_control = openvr_control.push(
        text(value_hint)
            .size(11)
            .font(style::MONO)
            .color(style::FAINT),
    );
    body = body.push(setting_row("OpenVR compat path", openvr_control));

    body = body.push(setting_row(
        "Controller forwarding",
        checkbox(d.settings.hid_forwarding())
            .label("Forward controllers over HID")
            .size(16.0)
            .on_toggle(Message::SetHid)
            .style(style::checkbox_style),
    ));

    // Footer: save state + action.
    let port_valid = settings::parse_port(&d.port_buf).is_some();
    let (hint, hint_color) = if !d.dbus_connected {
        ("Connect to the server to save settings.", style::FAINT)
    } else if d.saving {
        ("Saving…", style::MUTED)
    } else if !port_valid {
        ("Port must be a number between 1 and 65535.", style::RED)
    } else if d.settings_dirty {
        ("You have unsaved changes.", style::AMBER)
    } else {
        ("All changes are saved.", style::FAINT)
    };

    let can_save = d.settings_dirty && !d.saving && d.dbus_connected && port_valid;
    let save_kind = if can_save {
        ButtonKind::Primary
    } else {
        ButtonKind::Outline
    };
    let save_msg = if can_save {
        Some(Message::SaveSettings)
    } else {
        None
    };
    let save_label = if d.saving {
        "Saving…"
    } else if d.settings_dirty {
        "Save changes"
    } else {
        "Saved"
    };

    body = body.push(
        Row::new()
            .spacing(12)
            .align_y(Alignment::Center)
            .push(text(hint).size(12).color(hint_color))
            .push(space().width(Length::Fill))
            .push(small_button(save_label, save_msg, save_kind)),
    );

    card_section("Streaming settings", title_right, body).into()
}

/// System card: ADB devices + firewall state.
fn system_card(d: &Dashboard) -> Element<'_, Message> {
    let mut body = Column::new().spacing(10);

    // ADB devices.
    let adb_value: Element<'_, Message> = if !d.adb_available {
        text("adb is not installed")
            .size(13)
            .color(style::FAINT)
            .into()
    } else if d.adb_devices.is_empty() {
        text("No devices connected")
            .size(13)
            .color(style::MUTED)
            .into()
    } else {
        text(d.adb_devices.join("   "))
            .size(13)
            .font(style::MONO)
            .color(style::TEXT)
            .into()
    };
    body = body.push(setting_row("Android devices", adb_value));

    // Firewall.
    let (fw_label, fw_color, fix_btn) = match d.firewall {
        None => ("Checking…".to_string(), style::MUTED, None),
        Some(crate::firewall::FirewallStatus::NoFirewall) => {
            ("No firewall detected".to_string(), style::MUTED, None)
        }
        Some(crate::firewall::FirewallStatus::Inactive) => (
            "ufw is installed but switched off".to_string(),
            style::MUTED,
            None,
        ),
        Some(crate::firewall::FirewallStatus::Allowed) => (
            "Port allowed by the firewall".to_string(),
            style::GREEN,
            None,
        ),
        Some(crate::firewall::FirewallStatus::NeedsSetup) => (
            if d.firewall_busy {
                "Asking for permission…".to_string()
            } else {
                format!("Port {} is blocked by ufw", d.settings.port())
            },
            style::AMBER,
            Some(
                button(
                    text(if d.firewall_busy {
                        "Setting up…"
                    } else {
                        "Allow in firewall"
                    })
                    .size(13)
                    .font(style::BOLD)
                    .color(if d.firewall_busy {
                        style::FAINT
                    } else {
                        Color::WHITE
                    }),
                )
                .padding([6, 14])
                .style(move |theme, status| style::button_style(ButtonKind::Primary, theme, status))
                .on_press_maybe(if d.firewall_busy {
                    None
                } else {
                    Some(Message::FixFirewall)
                }),
            ),
        ),
    };

    let mut fw_row = Row::new()
        .spacing(12)
        .align_y(Alignment::Center)
        .push(text(fw_label).size(13).color(fw_color));
    if let Some(btn) = fix_btn {
        fw_row = fw_row.push(btn);
    }
    body = body.push(setting_row("Firewall", fw_row));

    card_section("System", None, body).into()
}

/// Activity log card.
fn logs_card(d: &Dashboard) -> Element<'_, Message> {
    let title_right: Option<Element<'_, Message>> = Some(
        Row::new()
            .spacing(8)
            .push(small_button(
                "Open log folder",
                Some(Message::OpenLogs),
                ButtonKind::Ghost,
            ))
            .into(),
    );

    let mut body = Column::new().spacing(CARD_GAP);

    if d.logs.is_empty() {
        body = body.push(
            container(
                text("No activity yet — start the server to see its output here.")
                    .size(12)
                    .font(style::MONO)
                    .color(style::LOG_MUTED),
            )
            .padding(14)
            .width(Length::Fill)
            .style(style::log_console),
        );
    } else {
        let mut lines = Column::new();
        for line in &d.logs {
            let color = match line.kind {
                LogKind::Server => style::LOG_TEXT,
                LogKind::Internal => style::LOG_INTERNAL,
                LogKind::Error => style::LOG_ERROR,
            };
            lines = lines.push(
                text(line.text.as_str())
                    .size(12)
                    .font(style::MONO)
                    .color(color),
            );
        }

        body = body.push(
            container(
                scrollable(lines)
                    .id(logs_scroll_id())
                    .height(Length::Fixed(220.0))
                    .style(style::log_scrollable),
            )
            .padding(10)
            .width(Length::Fill)
            .style(style::log_console),
        );
    }

    card_section("Activity", title_right, body).into()
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Rounded pill with a colored dot and bold label.
fn status_pill<'a>(label: &'a str, bg: Color, fg: Color) -> Container<'a, Message> {
    container(
        Row::new()
            .align_y(Alignment::Center)
            .spacing(7)
            .push(text("●").size(10).color(fg))
            .push(text(label).size(12).font(style::BOLD).color(fg)),
    )
    .padding([4, 12])
    .style(move |theme| style::pill(bg, theme))
}

/// Small stat box (label + value) used in the headset card.
fn stat_box(label: &str, value: String) -> Container<'_, Message> {
    container(
        Column::new()
            .spacing(2)
            .push(text(label).size(11).color(style::MUTED))
            .push(text(value).size(14).font(style::BOLD).color(style::TEXT)),
    )
    .padding([8, 14])
    .style(style::stat_box)
}

/// A row in the settings card: fixed-width label, then the control.
fn setting_row<'a>(
    label: &'a str,
    control: impl Into<Element<'a, Message>>,
) -> Element<'a, Message> {
    Row::new()
        .spacing(12)
        .align_y(Alignment::Center)
        .push(container(text(label).size(13).color(style::MUTED)).width(Length::Fixed(LABEL_WIDTH)))
        .push(control)
        .into()
}

/// A standard small button.
fn small_button<'a>(label: &'a str, msg: Option<Message>, kind: ButtonKind) -> Button<'a, Message> {
    let mut b = button(
        text(label)
            .size(13)
            .font(
                if matches!(
                    kind,
                    ButtonKind::Primary | ButtonKind::Success | ButtonKind::Danger
                ) {
                    style::BOLD
                } else {
                    Font::DEFAULT
                },
            )
            .color(button_text_color(kind)),
    )
    .padding([6, 14])
    .style(move |theme, status| style::button_style(kind, theme, status));

    if let Some(msg) = msg {
        b = b.on_press(msg);
    }
    b
}

/// Text color used inside buttons (matches [`style::button_style`]).
fn button_text_color(kind: ButtonKind) -> Color {
    match kind {
        ButtonKind::Primary | ButtonKind::Success | ButtonKind::Danger => Color::WHITE,
        ButtonKind::Ghost => style::MUTED,
        ButtonKind::DangerOutline => style::RED,
        ButtonKind::Outline => style::TEXT,
    }
}

/// Format a refresh rate without trailing zeroes.
fn trimmed_rate(rate: f64) -> String {
    if (rate - rate.round()).abs() < f64::EPSILON {
        format!("{}", rate.round() as u64)
    } else {
        format!("{rate:.1}")
    }
}

/// Format a duration as `m:ss`.
fn format_duration(duration: std::time::Duration) -> String {
    let secs = duration.as_secs();
    format!("{}:{:02}", secs / 60, secs % 60)
}

/// Task that scrolls the log console to the bottom.
pub fn snap_logs_to_bottom() -> iced::Task<Message> {
    operation::snap_to_end(logs_scroll_id())
}
