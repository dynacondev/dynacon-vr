//! Central visual design for the dashboard: palette, cards, pills, buttons
//! and input styles.
//!
//! The look is a clean "modern app" light theme: a soft gray page, white
//! cards with rounded corners and subtle borders, one accent color for
//! primary actions and semantic green/red/amber for state.

use iced::{
    Background, Border, Color, Shadow, Theme,
    border::Radius,
    font::Weight,
    widget::{button, checkbox, container, pick_list, scrollable, text_input},
};

/// Fonts used across the UI.
pub const BOLD: iced::Font = iced::Font {
    weight: Weight::Bold,
    ..iced::Font::DEFAULT
};
pub const MONO: iced::Font = iced::Font::MONOSPACE;
pub const MONO_BOLD: iced::Font = iced::Font {
    weight: Weight::Bold,
    ..iced::Font::MONOSPACE
};

// ---------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------

/// Page background.
pub const BG: Color = Color::from_rgb8(0xEF, 0xF2, 0xF7);
/// Card surface.
pub const SURFACE: Color = Color::WHITE;
/// Card border.
pub const BORDER: Color = Color::from_rgb8(0xE2, 0xE7, 0xF0);
/// Main text.
pub const TEXT: Color = Color::from_rgb8(0x1B, 0x24, 0x36);
/// Secondary text.
pub const MUTED: Color = Color::from_rgb8(0x64, 0x70, 0x89);
/// Disabled/hint text.
pub const FAINT: Color = Color::from_rgb8(0x9A, 0xA3, 0xB8);

/// Accent (primary actions, focus rings).
pub const PRIMARY: Color = Color::from_rgb8(0x34, 0x57, 0xD5);
/// Positive state (running, connected).
pub const GREEN: Color = Color::from_rgb8(0x15, 0x9D, 0x4C);
/// Destructive state (stop, revoke).
pub const RED: Color = Color::from_rgb8(0xD3, 0x2F, 0x2F);
/// Transitional state (starting, unsaved).
pub const AMBER: Color = Color::from_rgb8(0xB4, 0x5E, 0x09);

/// Tinted backgrounds for pills/chips.
pub const GREEN_TINT: Color = Color::from_rgb8(0xE4, 0xF4, 0xE9);
pub const RED_TINT: Color = Color::from_rgb8(0xFC, 0xEA, 0xEA);
pub const AMBER_TINT: Color = Color::from_rgb8(0xFB, 0xEF, 0xDD);
pub const BLUE_TINT: Color = Color::from_rgb8(0xE9, 0xEF, 0xFC);
pub const GRAY_TINT: Color = Color::from_rgb8(0xEE, 0xF1, 0xF6);

/// Inset stat boxes inside cards.
pub const STAT_BG: Color = Color::from_rgb8(0xF4, 0xF6, 0xFB);
pub const STAT_BORDER: Color = Color::from_rgb8(0xE8, 0xEC, 0xF4);

/// Log console.
pub const LOG_BG: Color = Color::from_rgb8(0x11, 0x16, 0x22);
pub const LOG_TEXT: Color = Color::from_rgb8(0xA6, 0xB4, 0xCE);
pub const LOG_MUTED: Color = Color::from_rgb8(0x5D, 0x69, 0x84);
pub const LOG_ERROR: Color = Color::from_rgb8(0xF2, 0x7D, 0x7D);
pub const LOG_INTERNAL: Color = Color::from_rgb8(0xE6, 0xB4, 0x5C);

/// Blend two colors (`t` = 0 keeps `a`, `t` = 1 gives `b`).
fn mix(a: Color, b: Color, t: f32) -> Color {
    Color {
        r: a.r * (1.0 - t) + b.r * t,
        g: a.g * (1.0 - t) + b.g * t,
        b: a.b * (1.0 - t) + b.b * t,
        a: a.a * (1.0 - t) + b.a * t,
    }
}

fn darken(c: Color, t: f32) -> Color {
    mix(c, Color::BLACK, t)
}

/// The application theme.
pub fn theme() -> Theme {
    Theme::custom(
        "DynaconVR",
        iced::theme::Palette {
            background: BG,
            text: TEXT,
            primary: PRIMARY,
            success: GREEN,
            warning: AMBER,
            danger: RED,
        },
    )
}

/// The root application style (page background).
pub fn app_style() -> iced::theme::Style {
    iced::theme::Style {
        background_color: BG,
        text_color: TEXT,
    }
}

// ---------------------------------------------------------------------------
// Buttons
// ---------------------------------------------------------------------------

/// The kinds of buttons used in the dashboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonKind {
    /// Filled accent button for the main action of a section.
    Primary,
    /// Filled green button (e.g. "Start server").
    Success,
    /// Filled red button (e.g. "Stop server").
    Danger,
    /// Quiet white button with a border, for secondary actions.
    Outline,
    /// Quiet red-outline button, for destructive secondary actions.
    DangerOutline,
    /// Borderless muted text button.
    Ghost,
}

impl ButtonKind {
    fn style(self, status: button::Status) -> button::Style {
        let text_color = match self {
            ButtonKind::Primary | ButtonKind::Success | ButtonKind::Danger => Color::WHITE,
            ButtonKind::Ghost => MUTED,
            ButtonKind::DangerOutline => RED,
            ButtonKind::Outline => TEXT,
        };

        let (base, hover, pressed) = match self {
            ButtonKind::Primary => (PRIMARY, darken(PRIMARY, 0.10), darken(PRIMARY, 0.20)),
            ButtonKind::Success => (GREEN, darken(GREEN, 0.10), darken(GREEN, 0.20)),
            ButtonKind::Danger => (RED, darken(RED, 0.10), darken(RED, 0.20)),
            ButtonKind::Outline => (SURFACE, GRAY_TINT, mix(GRAY_TINT, PRIMARY, 0.12)),
            ButtonKind::DangerOutline => (Color::TRANSPARENT, RED_TINT, mix(RED_TINT, RED, 0.10)),
            ButtonKind::Ghost => (Color::TRANSPARENT, GRAY_TINT, mix(GRAY_TINT, TEXT, 0.08)),
        };

        let border = Border {
            color: match self {
                ButtonKind::Outline => Color::from_rgb8(0xC9, 0xD2, 0xE1),
                ButtonKind::DangerOutline => mix(RED, SURFACE, 0.55),
                _ => Color::TRANSPARENT,
            },
            width: 1.0,
            radius: Radius::from(8.0),
        };

        let shadow = match self {
            ButtonKind::Primary | ButtonKind::Success | ButtonKind::Danger => Shadow {
                color: Color::from_rgba(0.12, 0.18, 0.33, 0.18),
                offset: iced::Vector::new(0.0, 1.0),
                blur_radius: 2.0,
            },
            _ => Shadow::default(),
        };

        match status {
            button::Status::Active => button::Style {
                background: Some(Background::Color(base)),
                text_color,
                border,
                shadow,
                snap: false,
            },
            button::Status::Hovered => button::Style {
                background: Some(Background::Color(hover)),
                text_color: if self == ButtonKind::Ghost {
                    TEXT
                } else {
                    text_color
                },
                border: Border {
                    color: darken(border.color, 0.08),
                    ..border
                },
                shadow,
                snap: false,
            },
            button::Status::Pressed => button::Style {
                background: Some(Background::Color(pressed)),
                text_color,
                border,
                shadow: Shadow::default(),
                snap: false,
            },
            button::Status::Disabled => button::Style {
                background: Some(Background::Color(match self {
                    ButtonKind::Ghost => Color::TRANSPARENT,
                    ButtonKind::DangerOutline => Color::TRANSPARENT,
                    ButtonKind::Outline => SURFACE,
                    _ => Color::from_rgb8(0xE7, 0xEB, 0xF2),
                })),
                text_color: FAINT,
                border: Border {
                    color: match self {
                        ButtonKind::Ghost => Color::TRANSPARENT,
                        ButtonKind::DangerOutline => Color::from_rgb8(0xEE, 0xD8, 0xD8),
                        _ => BORDER,
                    },
                    width: 1.0,
                    radius: Radius::from(8.0),
                },
                shadow: Shadow::default(),
                snap: false,
            },
        }
    }
}

/// Style function for a button of the given [`ButtonKind`].
pub fn button_style(kind: ButtonKind, _theme: &Theme, status: button::Status) -> button::Style {
    kind.style(status)
}

// ---------------------------------------------------------------------------
// Containers
// ---------------------------------------------------------------------------

/// White rounded card with a soft border.
pub fn card(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT),
        background: Some(Background::Color(SURFACE)),
        border: Border {
            color: BORDER,
            width: 1.0,
            radius: Radius::from(14.0),
        },
        shadow: Shadow {
            color: Color::from_rgba(0.16, 0.22, 0.38, 0.05),
            offset: iced::Vector::new(0.0, 1.0),
            blur_radius: 3.0,
        },
        snap: false,
    }
}

/// Tinted rounded pill (status chips).
pub fn pill(bg: Color, _theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT),
        background: Some(Background::Color(bg)),
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: Radius::from(999.0),
        },
        shadow: Shadow::default(),
        snap: false,
    }
}

/// Highlighted monospace box (PIN display).
pub fn pin_box(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT),
        background: Some(Background::Color(BLUE_TINT)),
        border: Border {
            color: mix(PRIMARY, SURFACE, 0.65),
            width: 1.0,
            radius: Radius::from(10.0),
        },
        shadow: Shadow::default(),
        snap: false,
    }
}

/// Small inset stat box.
pub fn stat_box(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT),
        background: Some(Background::Color(STAT_BG)),
        border: Border {
            color: STAT_BORDER,
            width: 1.0,
            radius: Radius::from(10.0),
        },
        shadow: Shadow::default(),
        snap: false,
    }
}

/// Dark log console surface.
pub fn log_console(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(LOG_TEXT),
        background: Some(Background::Color(LOG_BG)),
        border: Border {
            color: Color::from_rgb8(0x1E, 0x25, 0x36),
            width: 1.0,
            radius: Radius::from(10.0),
        },
        shadow: Shadow::default(),
        snap: false,
    }
}

/// Filled accent square for the header app mark.
pub fn accent_mark(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(Color::WHITE),
        background: Some(Background::Color(PRIMARY)),
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: Radius::from(7.0),
        },
        shadow: Shadow::default(),
        snap: false,
    }
}

/// Soft tinted backdrop for the header app mark.
pub fn accent_mark_outer(_theme: &Theme) -> container::Style {
    container::Style {
        text_color: Some(TEXT),
        background: Some(Background::Color(BLUE_TINT)),
        border: Border {
            color: mix(PRIMARY, SURFACE, 0.75),
            width: 1.0,
            radius: Radius::from(10.0),
        },
        shadow: Shadow::default(),
        snap: false,
    }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// Text input style: rounded, light, with an accent focus ring.
pub fn input_style(_theme: &Theme, status: text_input::Status) -> text_input::Style {
    let border_color = match status {
        text_input::Status::Active => Color::from_rgb8(0xC9, 0xD2, 0xE1),
        text_input::Status::Hovered => Color::from_rgb8(0xB4, 0xBF, 0xD2),
        text_input::Status::Focused { .. } => PRIMARY,
        text_input::Status::Disabled => BORDER,
    };

    text_input::Style {
        background: Background::Color(match status {
            text_input::Status::Disabled => GRAY_TINT,
            _ => Color::from_rgb8(0xF8, 0xFA, 0xFD),
        }),
        border: Border {
            color: border_color,
            width: 1.0,
            radius: Radius::from(8.0),
        },
        icon: MUTED,
        placeholder: FAINT,
        value: TEXT,
        selection: mix(PRIMARY, SURFACE, 0.55),
    }
}

/// Pick list style matching the text inputs.
pub fn pick_list_style(_theme: &Theme, status: pick_list::Status) -> pick_list::Style {
    let border_color = match status {
        pick_list::Status::Active => Color::from_rgb8(0xC9, 0xD2, 0xE1),
        pick_list::Status::Hovered => Color::from_rgb8(0xB4, 0xBF, 0xD2),
        pick_list::Status::Opened { .. } => PRIMARY,
    };

    pick_list::Style {
        text_color: TEXT,
        placeholder_color: FAINT,
        handle_color: MUTED,
        background: Background::Color(Color::from_rgb8(0xF8, 0xFA, 0xFD)),
        border: Border {
            color: border_color,
            width: 1.0,
            radius: Radius::from(8.0),
        },
    }
}

/// Checkbox style: accent fill when checked.
pub fn checkbox_style(_theme: &Theme, status: checkbox::Status) -> checkbox::Style {
    let is_checked = match status {
        checkbox::Status::Active { is_checked }
        | checkbox::Status::Hovered { is_checked }
        | checkbox::Status::Disabled { is_checked } => is_checked,
    };
    let is_disabled = matches!(status, checkbox::Status::Disabled { .. });
    let is_hovered = matches!(status, checkbox::Status::Hovered { .. });

    let (background, border_color) = if is_checked {
        if is_disabled {
            (GRAY_TINT, BORDER)
        } else {
            (PRIMARY, PRIMARY)
        }
    } else {
        (
            if is_disabled { GRAY_TINT } else { Color::WHITE },
            if is_disabled {
                BORDER
            } else if is_hovered {
                PRIMARY
            } else {
                Color::from_rgb8(0xC2, 0xCC, 0xDE)
            },
        )
    };

    checkbox::Style {
        background: Background::Color(background),
        icon_color: Color::WHITE,
        border: Border {
            color: border_color,
            width: 1.0,
            radius: Radius::from(5.0),
        },
        text_color: Some(if is_disabled { FAINT } else { TEXT }),
    }
}

/// Dark scrollbar for the log console.
pub fn log_scrollable(_theme: &Theme, _status: scrollable::Status) -> scrollable::Style {
    let rail = scrollable::Rail {
        background: Some(Background::Color(Color::from_rgb8(0x1B, 0x22, 0x33))),
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: Radius::from(4.0),
        },
        scroller: scrollable::Scroller {
            background: Background::Color(Color::from_rgb8(0x3A, 0x45, 0x60)),
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: Radius::from(4.0),
            },
        },
    };

    scrollable::Style {
        container: container::Style {
            text_color: Some(LOG_TEXT),
            background: None,
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: Radius::from(0.0),
            },
            shadow: Shadow::default(),
            snap: false,
        },
        vertical_rail: rail,
        horizontal_rail: rail,
        gap: Some(Background::Color(Color::from_rgb8(0x1B, 0x22, 0x33))),
        auto_scroll: scrollable::AutoScroll {
            background: Background::Color(Color::from_rgba(0.1, 0.14, 0.24, 0.6)),
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: Radius::from(6.0),
            },
            shadow: Shadow::default(),
            icon: LOG_MUTED,
        },
    }
}
