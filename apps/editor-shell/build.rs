fn main() {
    let config = origiri_build::configure(slint_build::CompilerConfiguration::new());
    // What only the main window shows.
    let own = ["canvas-image", "settings-fill"];
    origiri_build::compile_mirrored("ui/app.slint", "AppWindow", &own, config).unwrap();
}
