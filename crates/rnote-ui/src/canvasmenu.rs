// Imports
use crate::appwindow::RnAppWindow;
use gtk4::{
    Button, CompositeTemplate, Entry, Label, MenuButton, PopoverMenu, Widget, gio, glib,
    glib::clone, prelude::*, subclass::prelude::*,
};
use rnote_engine::Camera;
use std::cell::Cell;

mod imp {
    use super::*;

    #[derive(Default, Debug, CompositeTemplate)]
    #[template(resource = "/com/github/flxzt/rnote/ui/canvasmenu.ui")]
    pub(crate) struct RnCanvasMenu {
        #[template_child]
        pub(crate) menubutton: TemplateChild<MenuButton>,
        #[template_child]
        pub(crate) popovermenu: TemplateChild<PopoverMenu>,
        #[template_child]
        pub(crate) menu_model: TemplateChild<gio::MenuModel>,
        #[template_child]
        pub(crate) zoom_in_button: TemplateChild<Button>,
        #[template_child]
        pub(crate) zoom_out_button: TemplateChild<Button>,
        #[template_child]
        pub(crate) zoom_reset_button: TemplateChild<Button>,
        #[template_child]
        pub(crate) zoom_fit_width_button: TemplateChild<Button>,
        #[template_child]
        pub(crate) zoom_real_width_button: TemplateChild<Button>,
        #[template_child]
        pub(crate) fixedsize_quickactions_box: TemplateChild<gtk4::Box>,
        #[template_child]
        pub(crate) page_prev_button: TemplateChild<Button>,
        #[template_child]
        pub(crate) page_entry: TemplateChild<Entry>,
        #[template_child]
        pub(crate) page_next_button: TemplateChild<Button>,
        #[template_child]
        pub(crate) page_total_label: TemplateChild<Label>,
        pub(crate) current_page: Cell<usize>,
        pub(crate) total_pages: Cell<usize>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for RnCanvasMenu {
        const NAME: &'static str = "RnCanvasMenu";
        type Type = super::RnCanvasMenu;
        type ParentType = Widget;

        fn class_init(klass: &mut Self::Class) {
            klass.bind_template();
        }

        fn instance_init(obj: &glib::subclass::InitializingObject<Self>) {
            obj.init_template();
        }
    }

    impl ObjectImpl for RnCanvasMenu {
        fn constructed(&self) {
            self.parent_constructed();

            self.menubutton
                .get()
                .set_popover(Some(&self.popovermenu.get()));
        }

        fn dispose(&self) {
            self.dispose_template();
            while let Some(child) = self.obj().first_child() {
                child.unparent();
            }
        }
    }

    impl WidgetImpl for RnCanvasMenu {
        fn size_allocate(&self, width: i32, height: i32, baseline: i32) {
            self.parent_size_allocate(width, height, baseline);
            self.popovermenu.get().present();
        }
    }
}

glib::wrapper! {
    pub(crate) struct RnCanvasMenu(ObjectSubclass<imp::RnCanvasMenu>)
        @extends Widget,
        @implements gtk4::Accessible, gtk4::Buildable, gtk4::ConstraintTarget;
}

impl Default for RnCanvasMenu {
    fn default() -> Self {
        Self::new()
    }
}

impl RnCanvasMenu {
    pub(crate) fn new() -> Self {
        glib::Object::new()
    }

    pub(crate) fn popovermenu(&self) -> PopoverMenu {
        self.imp().popovermenu.get()
    }

    pub(crate) fn fixedsize_quickactions_box(&self) -> gtk4::Box {
        self.imp().fixedsize_quickactions_box.get()
    }

    pub(crate) fn init(&self, appwindow: &RnAppWindow) {
        self.imp()
            .zoom_reset_button
            .set_label(format!("{:.0}%", (100.0 * Camera::ZOOM_DEFAULT).round()).as_str());

        self.imp().page_entry.connect_activate(clone!(
            #[weak]
            appwindow,
            move |entry| {
                let Ok(page) = entry.text().trim().parse::<usize>() else {
                    return;
                };
                if page >= 1 {
                    appwindow.jump_to_page(page);
                }
            }
        ));

        self.imp().page_prev_button.connect_clicked(clone!(
            #[weak(rename_to = menu)]
            self,
            #[weak]
            appwindow,
            move |_| {
                let target = menu.imp().current_page.get().saturating_sub(1).max(1);
                appwindow.jump_to_page(target);
            }
        ));

        self.imp().page_next_button.connect_clicked(clone!(
            #[weak(rename_to = menu)]
            self,
            #[weak]
            appwindow,
            move |_| {
                let total = menu.imp().total_pages.get().max(1);
                let target = (menu.imp().current_page.get() + 1).min(total);
                appwindow.jump_to_page(target);
            }
        ));

        self.imp().popovermenu.connect_show(clone!(
            #[weak]
            appwindow,
            move |_| {
                if let Some(canvas) = appwindow.active_tab_canvas() {
                    appwindow.refresh_page_indicators(&canvas);
                }
            }
        ));
    }

    pub(crate) fn refresh_page_indicator(&self, current: usize, total: usize) {
        let imp = self.imp();
        imp.current_page.set(current);
        imp.total_pages.set(total);
        imp.page_total_label.set_text(&format!("/ {total}"));
        if !imp.page_entry.has_focus() {
            imp.page_entry.set_text(&current.to_string());
        }
        imp.page_prev_button.set_sensitive(current > 1);
        imp.page_next_button.set_sensitive(current < total);
    }

    pub(crate) fn refresh_zoom_reset_label(&self, zoom: f64) {
        self.imp()
            .zoom_reset_button
            .set_label(format!("{:.0}%", (100.0 * zoom).round()).as_str());
    }
}
