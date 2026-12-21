use dcvr_dashboard::{Dashboard, style};
use iced::{Size, Theme, window};

fn main() -> iced::Result {
    iced::application(Dashboard::new, Dashboard::update, Dashboard::view)
        .title(Dashboard::title)
        .subscription(Dashboard::subscription)
        .theme(|_: &Dashboard| style::theme())
        .style(|_: &Dashboard, _: &Theme| style::app_style())
        .window(window::Settings {
            size: Size::new(960.0, 900.0),
            min_size: Some(Size::new(660.0, 560.0)),
            exit_on_close_request: false,
            // Must match the installed .desktop file basename
            // (dcvr-dashboard.desktop): GNOME uses the Wayland app_id / X11
            // WM_CLASS to group the window with the launcher's dock icon.
            platform_specific: window::settings::PlatformSpecific {
                application_id: "dcvr-dashboard".into(),
                ..Default::default()
            },
            ..window::Settings::default()
        })
        .run()
}
