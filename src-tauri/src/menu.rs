use tauri::{
    menu::{
        CheckMenuItemBuilder, Menu, MenuBuilder, MenuItemBuilder, PredefinedMenuItem,
        SubmenuBuilder,
    },
    AppHandle, Emitter, Runtime,
};

pub const EVENT_LANGUAGE_CHANGED: &str = "upscaler:language-changed";
pub const EVENT_MENU_ACTION: &str = "upscaler:menu-action";

pub fn normalize_language(lang: &str) -> &'static str {
    let lower = lang.trim().to_ascii_lowercase();
    if lower.starts_with("uk") || lower.starts_with("ua") {
        "uk"
    } else {
        "en"
    }
}

pub fn build_app_menu<R: Runtime>(app: &AppHandle<R>, lang: &str) -> tauri::Result<Menu<R>> {
    let is_uk = normalize_language(lang) == "uk";

    // File menu
    let file_menu = {
        let builder = SubmenuBuilder::new(app, if is_uk { "Файл" } else { "File" })
            .item(
                &MenuItemBuilder::with_id(
                    "open-files",
                    if is_uk { "Відкрити файли…" } else { "Open Files…" },
                )
                .accelerator("CmdOrCtrl+O")
                .build(app)?,
            )
            .item(
                &MenuItemBuilder::with_id(
                    "open-folder",
                    if is_uk { "Відкрити папку…" } else { "Open Folder…" },
                )
                .accelerator("CmdOrCtrl+Shift+O")
                .build(app)?,
            )
            .separator()
            .item(
                &MenuItemBuilder::with_id(
                    "export-current",
                    if is_uk { "Зберегти поточне…" } else { "Export Current…" },
                )
                .accelerator("CmdOrCtrl+S")
                .build(app)?,
            )
            .item(
                &MenuItemBuilder::with_id(
                    "export-folder",
                    if is_uk {
                        "Експорт пакета в папку…"
                    } else {
                        "Export Batch to Folder…"
                    },
                )
                .build(app)?,
            )
            .item(
                &MenuItemBuilder::with_id(
                    "export-zip",
                    if is_uk {
                        "Експорт пакета в ZIP…"
                    } else {
                        "Export Batch to ZIP…"
                    },
                )
                .build(app)?,
            )
            .separator()
            .item(
                &MenuItemBuilder::with_id(
                    "model-manager",
                    if is_uk { "Менеджер моделей…" } else { "Model Manager…" },
                )
                .accelerator("CmdOrCtrl+M")
                .build(app)?,
            );

        #[cfg(not(target_os = "macos"))]
        let builder = builder.separator().quit();

        builder.build()?
    };

    // Edit menu
    let edit_menu = SubmenuBuilder::new(app, if is_uk { "Редагування" } else { "Edit" })
        .undo()
        .redo()
        .separator()
        .cut()
        .copy()
        .paste()
        .select_all()
        .build()?;

    // View menu
    let view_menu = {
        let builder = SubmenuBuilder::new(app, if is_uk { "Вигляд" } else { "View" })
            .item(
                &MenuItemBuilder::with_id(
                    "zoom-fit",
                    if is_uk { "За розміром вікна" } else { "Zoom to Fit" },
                )
                .accelerator("CmdOrCtrl+0")
                .build(app)?,
            )
            .item(
                &MenuItemBuilder::with_id("zoom-100", "100% (1:1 Retina)")
                    .accelerator("CmdOrCtrl+1")
                    .build(app)?,
            )
            .item(
                &MenuItemBuilder::with_id("zoom-200", "200%")
                    .accelerator("CmdOrCtrl+2")
                    .build(app)?,
            );

        #[cfg(target_os = "macos")]
        let builder = builder.separator().fullscreen();

        builder.build()?
    };

    // Language menu
    let language_menu = SubmenuBuilder::new(
        app,
        if is_uk { "Мова (Language)" } else { "Language" },
    )
    .item(
        &CheckMenuItemBuilder::with_id("lang-en", "English")
            .checked(!is_uk)
            .build(app)?,
    )
    .item(
        &CheckMenuItemBuilder::with_id("lang-uk", "Українська")
            .checked(is_uk)
            .build(app)?,
    )
    .build()?;

    let mut menu_builder = MenuBuilder::new(app);

    #[cfg(target_os = "macos")]
    {
        let app_menu = SubmenuBuilder::new(app, "Upscaler")
            .item(&PredefinedMenuItem::about(app, None, None)?)
            .separator()
            .services()
            .separator()
            .hide()
            .hide_others()
            .show_all()
            .separator()
            .quit()
            .build()?;
        menu_builder = menu_builder.item(&app_menu);
    }

    menu_builder = menu_builder
        .item(&file_menu)
        .item(&edit_menu)
        .item(&view_menu)
        .item(&language_menu);

    #[cfg(target_os = "macos")]
    {
        let window_menu = SubmenuBuilder::new(app, if is_uk { "Вікно" } else { "Window" })
            .minimize()
            .maximize()
            .separator()
            .close_window()
            .build()?;
        menu_builder = menu_builder.item(&window_menu);
    }

    menu_builder.build()
}

pub fn handle_menu_event<R: Runtime>(app: &AppHandle<R>, id: &str) {
    match id {
        "lang-en" | "lang-uk" => {
            let lang = if id == "lang-uk" { "uk" } else { "en" };
            if let Ok(menu) = build_app_menu(app, lang) {
                let _ = app.set_menu(menu);
            }
            let _ = app.emit(EVENT_LANGUAGE_CHANGED, lang);
        }
        "open-files"
        | "open-folder"
        | "export-current"
        | "export-folder"
        | "export-zip"
        | "model-manager"
        | "zoom-fit"
        | "zoom-100"
        | "zoom-200" => {
            let _ = app.emit(EVENT_MENU_ACTION, id);
        }
        _ => {}
    }
}
