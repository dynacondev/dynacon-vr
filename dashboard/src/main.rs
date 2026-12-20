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
            ..window::Settings::default()
        })
        .run()
}
