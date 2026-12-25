//! The editor markers as a feature: one editor-only node over the final image.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Slot};

use crate::{EditorMarkersPass, EditorMarkersPorts};

/// The editor's markers ([`crate`]).
pub struct EditorMarkersFeature;

impl Feature for EditorMarkersFeature {
    fn id(&self) -> &'static str {
        "helio.editor_markers"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.node(
            pass_node(
                "editor_markers",
                "Output: Editor Markers",
                "Passes: Output",
                "Draws what the host published as editor markers (another participant's camera \
                 model and name tag) in the scene, over the final image, dimmed where the \
                 scene hides them. Editor only.",
                |build| {
                    let frame = &build.env.frame;
                    let pass = EditorMarkersPass::new(
                        build.env.device,
                        build.env.queue,
                        frame.surface_format,
                        [frame.width, frame.height],
                    );
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            // Over the selection outline (slot 5), under the sprites, the
            // performance overlay and the debug lines.
            .with_ports::<EditorMarkersPorts>()
            .editor_only()
            .in_slot(Slot::Display, 6),
        );
    }
}
