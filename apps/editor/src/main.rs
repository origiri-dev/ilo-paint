use std::cell::RefCell;
use std::rc::Rc;

use anyhow::Result;
use origami_viewport::{ViewportBridge, VulkanContext};
use rafgra_viewport::Viewport;
use slint::ComponentHandle;

slint::include_modules!();

struct ViewportGpu {
    viewport: Viewport,
    bridge: ViewportBridge,
}

fn main() -> Result<()> {
    slint::BackendSelector::new()
        .require_wgpu_30(slint::wgpu_30::WGPUConfiguration::Automatic(
            ViewportBridge::recommended_wgpu_settings(),
        ))
        .select()?;

    let app = AppWindow::new()?;
    let gpu: Rc<RefCell<Option<ViewportGpu>>> = Rc::new(RefCell::new(None));

    let notifier_gpu = gpu.clone();
    let notifier_app = app.as_weak();
    app.window().set_rendering_notifier(move |state, graphics_api| {
        let slint::GraphicsAPI::WGPU30 { device, queue, .. } = graphics_api else {
            return;
        };
        match state {
            slint::RenderingState::RenderingSetup => {
                let result = (|| -> Result<ViewportGpu> {
                    let ctx = unsafe { VulkanContext::from_wgpu(device, queue) }?;
                    let viewport = unsafe { Viewport::new(&ctx) }?;
                    let mut bridge = ViewportBridge::new(960, 640);
                    bridge.ensure_texture(device)?;
                    Ok(ViewportGpu { viewport, bridge })
                })();
                match result {
                    Ok(created) => {
                        if let (Some(app), Ok(image)) =
                            (notifier_app.upgrade(), created.bridge.to_slint_image())
                        {
                            app.set_viewport_image(image);
                        }
                        *notifier_gpu.borrow_mut() = Some(created);
                    }
                    Err(err) => eprintln!("rafgra: viewport setup failed: {err:#}"),
                }
            }
            slint::RenderingState::BeforeRendering => {
                let mut guard = notifier_gpu.borrow_mut();
                let Some(g) = guard.as_mut() else { return };
                let frame = (|| -> Result<bool> {
                    let (width, height) = (g.bridge.width(), g.bridge.height());
                    let (texture, recreated) = g.bridge.ensure_texture(device)?;
                    unsafe {
                        g.viewport
                            .render_to_texture(device, queue, texture, width, height)
                    }?;
                    Ok(recreated)
                })();
                match frame {
                    Ok(true) => {
                        if let (Some(app), Ok(image)) =
                            (notifier_app.upgrade(), g.bridge.to_slint_image())
                        {
                            app.set_viewport_image(image);
                        }
                    }
                    Ok(false) => {}
                    Err(err) => eprintln!("rafgra: frame render failed: {err:#}"),
                }
                drop(guard);
                if let Some(app) = notifier_app.upgrade() {
                    app.window().request_redraw();
                }
            }
            _ => {}
        }
    })?;

    let resize_gpu = gpu.clone();
    app.on_viewport_resized(move |width, height| {
        if let Some(g) = resize_gpu.borrow_mut().as_mut() {
            g.bridge.resize(width as u32, height as u32);
        }
    });

    app.run()?;
    Ok(())
}
