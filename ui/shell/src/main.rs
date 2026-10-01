use std::{env, process};

use tauri::{
    webview::{NewWindowResponse, WebviewWindowBuilder},
    Manager, Url, WebviewUrl,
};

fn dashboard_url() -> Result<Url, String> {
    let mut args = env::args().skip(1);
    let mut raw = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--url" => raw = args.next(),
            "-h" | "--help" => {
                println!("Usage: smartcampus-shell --url http://jetson-host:8765/");
                process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let raw = raw.ok_or_else(|| "missing --url".to_string())?;
    let url = Url::parse(&raw).map_err(|error| format!("invalid dashboard URL: {error}"))?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err("dashboard URL must be an http(s) URL with a host".to_string());
    }
    Ok(url)
}

fn same_origin(left: &Url, right: &Url) -> bool {
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
}

fn main() {
    let dashboard = dashboard_url().unwrap_or_else(|error| {
        eprintln!("SmartCampus: {error}");
        process::exit(2);
    });
    let allowed_origin = dashboard.clone();

    tauri::Builder::default()
        .setup(move |app| {
            let popup_app = app.handle().clone();
            let popup_origin = allowed_origin.clone();

            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(dashboard.clone()))
                .title("SmartCampus")
                .inner_size(1500.0, 920.0)
                .min_inner_size(1080.0, 700.0)
                .resizable(true)
                .center()
                .on_navigation(move |url| same_origin(&allowed_origin, url))
                .on_new_window(move |url, features| {
                    if !same_origin(&popup_origin, &url) {
                        return NewWindowResponse::Deny;
                    }
                    let label = if url.query_pairs().any(|(key, value)| key == "window" && value == "lcd") {
                        "lcd"
                    } else {
                        "secondary"
                    };
                    if let Some(existing) = popup_app.get_webview_window(label) {
                        let _ = existing.set_focus();
                        return NewWindowResponse::Deny;
                    }
                    let window = WebviewWindowBuilder::new(
                        &popup_app,
                        label,
                        WebviewUrl::External("about:blank".parse().expect("valid blank URL")),
                    )
                    .window_features(features)
                    .title("SmartCampus")
                    .build()
                    .expect("could not create SmartCampus window");
                    NewWindowResponse::Create { window }
                })
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("SmartCampus native shell failed");
}
